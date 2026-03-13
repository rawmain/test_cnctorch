import torch
import torch.utils.data as data_utils
import signal
import sys
import os
import logging
import math
import json
import time
import torch.nn as nn
import random
import numpy as np
from tqdm import tqdm

import torch_xla
import torch_xla.core.xla_model as xm
import torch_xla.distributed.xla_multiprocessing as xmp
import torch_xla.distributed.parallel_loader as pl

import utils
import utils.workspace as ws
from utils.eval_metric import IOU
from utils.cad_meshing import create_mesh_mc
from networks.model import Model
import utils.dataloader as dataloader
from utils.Logger import Logger
import utils.utils as utils



class LearningRateSchedule:
	def get_learning_rate(self, epoch):
		pass


class ConstantLearningRateSchedule(LearningRateSchedule):
	def __init__(self, value):
		self.value = value

	def get_learning_rate(self, epoch):
		return self.value


class StepLearningRateSchedule(LearningRateSchedule):
	def __init__(self, initial, interval, factor):
		self.initial = initial
		self.interval = interval
		self.factor = factor

	def get_learning_rate(self, epoch):

		return self.initial * (self.factor ** (epoch // self.interval))


class WarmupLearningRateSchedule(LearningRateSchedule):
	def __init__(self, initial, warmed_up, length):
		self.initial = initial
		self.warmed_up = warmed_up
		self.length = length

	def get_learning_rate(self, epoch):
		if epoch > self.length:
			return self.warmed_up
		return self.initial + (self.warmed_up - self.initial) * epoch / self.length


def get_learning_rate_schedules(specs):

	schedule_specs = specs["LearningRateSchedule"]
	print(schedule_specs)

	schedules = []

	for schedule_specs in schedule_specs:
		if schedule_specs["Type"] == "Step":

			schedules.append(
				StepLearningRateSchedule(
					schedule_specs["Initial"],
					schedule_specs["Interval"],
					schedule_specs["Factor"],
				)
			)
		elif schedule_specs["Type"] == "Warmup":
			schedules.append(
				WarmupLearningRateSchedule(
					schedule_specs["Initial"],
					schedule_specs["Final"],
					schedule_specs["Length"],
				)
			)
		elif schedule_specs["Type"] == "Constant":
			schedules.append(ConstantLearningRateSchedule(schedule_specs["Value"]))

		else:
			raise Exception(
				'no known learning rate schedule of type "{}"'.format(
					schedule_specs["Type"]
				)
			)

	return schedules

def get_spec_with_default(specs, key, default):
	try:
		return specs[key]
	except KeyError:
		return default

def init_seeds(seed=0):
    torch.manual_seed(seed)
    # XLA does not use cudnn; no need for cuda-specific seeds
    np.random.seed(seed)
    random.seed(seed)


def _mp_fn(index, args):
    """Entry point for each TPU device process.

    Args:
        index: The index of this process (0..num_devices-1).
        args: Parsed command-line arguments.
    """
    # Get the XLA device for this process
    device = xm.xla_device()
    ordinal = xm.get_ordinal()
    world_size = xm.xrt_world_size()

    init_seeds(seed=ordinal)

    experiment_directory = args.experiment_directory
    continue_from = args.continue_from
    input_object = args.input_object

    out_dir = 'checkpoints/' + experiment_directory + '/'

    # Only log from master process
    if ordinal == 0:
        logger = logging.getLogger()
        handler = logging.FileHandler(out_dir + 'logfile.log')
        logger.addHandler(handler)
        logger.debug("running " + out_dir)

    specs = ws.load_experiment_specifications('configs')

    if ordinal == 0:
        logging.info("Experiment description: \n" + specs["Description"])

    arch = __import__("networks." + specs["NetworkArch"], fromlist=["PolyNet", "Decoder"])

    checkpoints = list(
        range(
            specs["SnapshotFrequency"],
            specs["NumEpochs"] + 1,
            specs["SnapshotFrequency"],
        )
    )

    for checkpoint in specs["AdditionalSnapshots"]:
        checkpoints.append(checkpoint)
    checkpoints.sort()
    if ordinal == 0:
        print(checkpoints)
    lr_schedules = get_learning_rate_schedules(specs)

    batch_size = get_spec_with_default(specs, "BatchSize", 1)

    def save_checkpoints(epoch):
        # Only save from master process
        if ordinal == 0:
            ws.save_model_parameters(out_dir, str(epoch) + ".pth", operation, optimizer_operation, epoch)
        # Barrier to ensure checkpoint is saved before all processes continue
        xm.rendezvous('save_checkpoint')

    def signal_handler(sig, frame):
        logging.info("Stopping early...")
        sys.exit(0)

    def adjust_learning_rate(lr_schedules, optimizer, epoch):

        for i, param_group in enumerate(optimizer.param_groups):
            param_group["lr"] = lr_schedules[0].get_learning_rate(epoch)
            if ordinal == 0:
                print(param_group["lr"])

    start_time = time.time()
    signal.signal(signal.SIGINT, signal_handler)


    # Create model and move to XLA device
    operation = Model(ef_dim=256)
    operation = operation.to(device)


    num_epochs = specs["NumEpochs"]
    mse = nn.MSELoss(reduction='mean')


    if args.input_object is not None:
        occ_dataset_train = dataloader.DataLoader(
            test_flag=True, inpt=args.input_object
        )
        occ_dataset_test = dataloader.DataLoader(
            test_flag=True, inpt=args.input_object
        )

    # Distributed sampler for TPU data parallelism
    train_sampler = torch.utils.data.distributed.DistributedSampler(
        occ_dataset_train,
        num_replicas=world_size,
        rank=ordinal,
        shuffle=False,
    )

    train_loader = data_utils.DataLoader(
        occ_dataset_train,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=4,
        drop_last=True,
    )

    test_sampler = torch.utils.data.distributed.DistributedSampler(
        occ_dataset_test,
        num_replicas=world_size,
        rank=ordinal,
        shuffle=False,
    )

    test_loader = data_utils.DataLoader(
        occ_dataset_test,
        batch_size=batch_size,
        sampler=test_sampler,
        num_workers=4,
        drop_last=True,
    )


    num_scenes = len(occ_dataset_train)
    if ordinal == 0:
        logging.info("There are {} shapes".format(num_scenes))
        logging.info("World size: {} TPU devices".format(world_size))

    logging.debug(operation)
    optimizer_operation = torch.optim.Adam(
        [
            {
                "params": (operation.parameters()),
                "lr": lr_schedules[0].get_learning_rate(0),
                "betas": (0.5, 0.999),
            },
        ]
    )


    start_epoch = 0
    if continue_from is not None:

        if ordinal == 0:
            logging.info('continuing from "{}"'.format(continue_from))
        load = torch.load(out_dir + 'operation_checkpoint_' + str(continue_from) + '.pth', map_location='cpu')
        operation.load_state_dict(load["operation_state_dict"])
        optimizer_operation.load_state_dict(load["optimizer_state_dict"])
        model_epoch = load["epoch"]
        start_epoch = model_epoch + 1
        if ordinal == 0:
            logging.debug("loaded")
            logging.info("starting from epoch {}".format(start_epoch))

    operation.train()



    last_epoch_time = 0
    best_iou = torch.zeros(len(train_loader))


    # Training
    BEST_IOU = 0
    for epoch in range(start_epoch, start_epoch + num_epochs):

        train_sampler.set_epoch(epoch)
        adjust_learning_rate(lr_schedules, optimizer_operation, epoch - start_epoch)

        # Wrap train_loader with TPU parallel loader for efficient host-to-device transfer
        para_train_loader = pl.MpDeviceLoader(train_loader, device)

        TOTAL_LOSS = 0
        for inds_inout, all_points, all_points_high, dimension, shape_names in tqdm(para_train_loader, disable=(ordinal != 0)):

            # Data is already on the XLA device thanks to MpDeviceLoader
            current = -torch.ones_like(inds_inout)
            current_high = -torch.ones(batch_size, 256*256*256, device=device).float()

            total_loss, outputs = operation(current, current_high, all_points, all_points_high, inds_inout, 100, out_dir, torch.mean(best_iou.detach()), dimension, epoch, False)


            if not math.isnan(total_loss.item()):
                TOTAL_LOSS += total_loss.detach() / len(train_loader)


            optimizer_operation.zero_grad()
            total_loss.backward()
            # Use xm.optimizer_step to synchronize gradients across TPU devices
            xm.optimizer_step(optimizer_operation)

            del total_loss
            del outputs




        if (epoch - start_epoch + 1) in checkpoints:
            save_checkpoints(epoch)

        # Testing
        if (epoch + 1) % 1 == 0:
            IOU_total = []
            with torch.no_grad():
                para_test_loader = pl.MpDeviceLoader(test_loader, device)
                inds_inout, all_points, all_points_high, dimension, shape_names = next(iter(para_test_loader))

                current = -torch.ones_like(inds_inout)
                current_high = -torch.ones(batch_size, 256*256*256, device=device).float()

                _, outputs, outputs_high = operation(current, current_high, all_points, all_points_high, inds_inout, 100, out_dir, best_iou[shape_names], dimension, epoch, True)
                iou = IOU(outputs, inds_inout)
                IOU_total.append(iou)
                if best_iou[shape_names] < iou:
                    best_iou[shape_names] = iou

                outputs_high = 0.5 * (-torch.sign(outputs_high) + 1)
                samples = all_points_high

                # Only master process writes mesh output
                if ordinal == 0:
                    create_mesh_mc(samples, outputs_high, dimension, os.path.join("output", experiment_directory, input_object[:-4]))

                average_best_iou = sum(IOU_total) / len(IOU_total)
            if ordinal == 0:
                logging.debug('Average IOU:\t{:.6f}'.format(average_best_iou))


        if BEST_IOU < average_best_iou:

            BEST_IOU = average_best_iou
            if ordinal == 0:
                model_path = out_dir + "operation_checkpoint_" + str(epoch) + ".pth"
                torch.save({
                    'epoch': epoch,
                    'operation_state_dict': operation.state_dict(),
                    'optimizer_state_dict': optimizer_operation.state_dict(),
                }, model_path)
                model_path2 = out_dir + "best_checkpoint" + ".pth"
                torch.save({
                    'epoch': epoch,
                    'operation_state_dict': operation.state_dict(),
                    'optimizer_state_dict': optimizer_operation.state_dict(),
                }, model_path2)
                logging.debug('BEST IOU:\t{:.6f}'.format(BEST_IOU))

            xm.rendezvous('save_best_checkpoint')

            seconds_elapsed = time.time() - start_time
            ava_epoch_time = (seconds_elapsed - last_epoch_time) / 10
            last_epoch_time = seconds_elapsed

        if ordinal == 0:
            logging.debug("epoch = {}/{} , \
                total_loss={:.6f}".format(epoch, num_epochs + start_epoch, TOTAL_LOSS))



if __name__ == "__main__":

	import argparse

	arg_parser = argparse.ArgumentParser(description="Train a Network on TPU v4-32")
	arg_parser.add_argument(
		"--experiment",
		"-e",
		dest="experiment_directory",
		required=True,
		help="The experiment directory. This directory should include "
		+ "experiment specifications in 'specs.json', and logging will be "
		+ "done in this directory as well.",
	)
	arg_parser.add_argument(
		"--continue",
		"-c",
		dest="continue_from",
		help="A snapshot to continue from. This can be an integer corresponding to an epochal snapshot.",
	)

	arg_parser.add_argument(
		"--input_object",
		"-i",
		dest = "input_object",
		required = True,
		help = "The object name"

	)

	arg_parser.add_argument(
		"--num_devices",
		"-n",
		dest="num_devices",
		type=int,
		default=16,
		help="Number of TPU devices to use (default: 16 for v4-32)",
	)


	utils.add_common_args(arg_parser)

	args = arg_parser.parse_args()

	utils.configure_logging(args)

	if args.input_object == 'all':
		args.input_object = None

	directory_path = "checkpoints/" + str(args.experiment_directory)

	# Check if the directory already exists
	if not os.path.exists(directory_path):
		# If it doesn't exist, create it
		os.makedirs(directory_path)
		print(f"Directory '{directory_path}' created.")
	else:
		print(f"Directory '{directory_path}' already exists.")


	directory_path = "output/" + str(args.experiment_directory)
	# Check if the directory already exists
	if not os.path.exists(directory_path):
		# If it doesn't exist, create it
		os.makedirs(directory_path)
		print(f"Directory '{directory_path}' created.")
	else:
		print(f"Directory '{directory_path}' already exists.")

	# Launch distributed training across TPU devices
	# TPU v4-32 has 16 chips; each chip is one XLA device
	xmp.spawn(_mp_fn, args=(args,), nprocs=args.num_devices)
