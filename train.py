#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import torch
import open3d as o3d
from random import randint
from utils.loss_utils import calculate_loss, l1_loss
from gaussian_renderer import render_surfel, render_initial, render_volume, network_gui
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
import numpy as np
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
from datetime import datetime
from torchvision.utils import save_image, make_grid
import torch.nn.functional as F
from utils.image_utils import visualize_depth
from utils.graphics_utils import linear_to_srgb
from utils.mesh_utils import GaussianExtractor, post_process_mesh
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False






def patch_residual_weight_at(args, iteration, first_joint, last):
    """Inclusive steps. A single block keeps the initial weight."""
    start = getattr(args, "lambda_patch_residual", 0.0)
    end = getattr(args, "lambda_patch_residual_end", None)
    if end is None or start == end:
        return start
    interval = args.patch_residual_decay_interval
    drops = (last - first_joint) // interval
    block = (iteration - first_joint) // interval
    if block == 0:
        return start
    if block == drops:
        return end
    return start + (end - start) * (block / drops)


def training(dataset, opt, pipe, testing_iterations, saving_iterations,
             checkpoint_iterations, checkpoint, model_path, debug_from=None,
             joint_args=None):
    first_iter = 0
    tb_writer = prepare_output_and_logger()

    # Set up parameters 
    TOT_ITER = opt.iterations + 1
    TEST_INTERVAL = 1000
    MESH_EXTRACT_INTERVAL = 2000

    gt_names = tuple(
        name for name in ("albedo", "metallic", "roughness", "normal", "depth")
        if getattr(opt, f"use_gt_{name}_loss")
    )
    for name in gt_names:
        assert getattr(opt, f"lambda_gt_{name}") >= 0, (
            f"lambda_gt_{name} must be non-negative"
        )
    # Scene camera loading uses this to load only explicitly enabled GT maps.
    dataset.material_gt_names = gt_names

    # For real scenes
    USE_ENV_SCOPE = opt.use_env_scope  # False
    if USE_ENV_SCOPE:
        center = [float(c) for c in opt.env_scope_center]
        ENV_CENTER = torch.tensor(center, device='cuda')
        ENV_RADIUS = opt.env_scope_radius
        REFL_MSK_LOSS_W = 0.4


    gaussians = GaussianModel(dataset.sh_degree)
    set_gaussian_para(gaussians, opt, vol=(opt.volume_render_until_iter > opt.init_until_iter)) # #
    load_model_path = None if joint_args is None else joint_args.ref_model_path
    load_iteration = None if joint_args is None else joint_args.ref_iteration
    scene = Scene(
        dataset,
        gaussians,
        load_iteration=load_iteration,
        load_model_path=load_model_path,
        shuffle=load_model_path is None,
    )  # init all parameters(pos, scale, rot...) from pcds
    if scene.loaded_iter is not None:
        first_iter = scene.loaded_iter
        if first_iter >= opt.indirect_from_iter:
            opt.indirect = 1
        if opt.indirect:
            gaussians.load_mesh_from_ply(scene.load_model_path, first_iter)
    gaussians.training_setup(opt)
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    gaussExtractor = GaussianExtractor(gaussians, render_initial, pipe, bg_color=bg_color) 

    mv_weights = getattr(joint_args, "mv_weights", None)
    mv_teacher = None
    joint_model = None
    patch_optimizer = None
    joint_camera_sampler = None

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    ema_dist_for_log = 0.0
    ema_normal_for_log = 0.0
    ema_normal_smooth_for_log = 0.0
    ema_depth_smooth_for_log = 0.0
    ema_psnr_for_log = 0.0
    psnr_test = 0

    progress_bar = tqdm(range(first_iter, TOT_ITER), desc="Training progress")
    first_iter += 1
    iteration = first_iter

    print(f'Propagation until: {opt.normal_prop_until_iter }')
    print(f'Densify until: {opt.densify_until_iter}')
    print(f'Total iterations: {TOT_ITER}')


    initial_stage = opt.initial
    if not initial_stage:
        opt.init_until_iter = 0


    # Training loop
    while iteration < TOT_ITER:
        iter_start.record()

        gaussians.update_learning_rate(iteration)


        # Increase SH levels every 1000 iterations
        if iteration > opt.feature_rest_from_iter and iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # Control the init stage
        if iteration > opt.init_until_iter:
            initial_stage = False
        
        # Control the indirect stage
        if iteration == opt.indirect_from_iter + 1:
            opt.indirect = 1


        if iteration == (opt.volume_render_until_iter + 1) and opt.volume_render_until_iter > opt.init_until_iter:
            reset_gaussian_para(gaussians, opt)

        # Initialize envmap
        if not initial_stage:
            if iteration <= opt.volume_render_until_iter:
                envmap2 = gaussians.get_envmap_2 
                envmap2.build_mips()
            else:
                envmap = gaussians.get_envmap 
                envmap.build_mips()

        # Set render
        render = select_render_method(iteration, opt, initial_stage)
        mv_targets = None
        joint_step = (
            joint_args is not None and not mv_weights
            and render is render_surfel
            and iteration > getattr(joint_args, "joint_after_iter", 0)
        )

        if joint_step:
            if joint_model is None:
                first_joint_iter = iteration
                # [UPSTREAM Ref-Gaussian] af7691a train.py::training
                # [REF-MV MODIFICATION] Lazily allocate joint state at the first
                # surfel step, after any upstream initial/volume topology changes.
                from ref_mv.joint import CameraSampler, initialize_joint
                if getattr(joint_args, "joint_envmap_lr", None) is not None:
                    for param_group in gaussians.optimizer.param_groups:
                        if param_group["name"] in ("env", "env2"):
                            param_group["lr"] = joint_args.joint_envmap_lr
                joint_model, patch_optimizer = initialize_joint(
                    gaussians=gaussians,
                    mv_checkpoint=joint_args.mv_checkpoint,
                    feature_dim=joint_args.feature_dim,
                    feature_lr=joint_args.gs_feature_lr,
                    patch_lr=joint_args.gs_patch_lr,
                    joint_checkpoint=joint_args.joint_checkpoint,
                    expected_iteration=scene.loaded_iter,
                    feature_source=joint_args.feature_source,
                    coord_bounds=joint_args.coord_bounds,
                    coord_feature_lr=joint_args.coord_feature_lr,
                )
                # [REF-MV MODIFICATION] D-024: prepare once before any Joint update.
                joint_model.prepare_confidence(scene, pipe, background, joint_args)
                # [REF-MV MODIFICATION] D-030: only Coord Joint with ICC reads partitions.
                feature_icc = getattr(joint_args, "lambda_feature_icc", 0.)
                mr_icc = getattr(joint_args, "lambda_mr_icc", 0.)
                if feature_icc or mr_icc:
                    from ref_mv.icc import icc_loss, load_regions
                    regions = load_regions(scene.getTrainCameras(), joint_args.icc_regions)
                joint_camera_sampler = CameraSampler(
                    scene.getTrainCameras(),
                    joint_args.num_views,
                    joint_args.neighbor_k,
                )

            gaussians.optimizer.zero_grad(set_to_none=True)
            patch_optimizer.zero_grad(set_to_none=True)
            joint_cameras = joint_camera_sampler.sample()
            joint_output = joint_model(
                joint_cameras,
                pipe,
                background,
                opt,
                # [REF-MV MODIFICATION] Keep the old second full render while
                # upstream densification still consumes its screen-space stats.
                reuse_rasterization=iteration >= opt.densify_until_iter,
            )
            joint_losses = []
            joint_tb = []
            for camera, package in zip(joint_cameras, joint_output["render_pkgs"]):
                view_loss, view_tb = calculate_loss(
                    camera,
                    gaussians,
                    package,
                    opt,
                    iteration,
                    enable_gt_losses=not initial_stage,
                )
                joint_losses.append(view_loss)
                joint_tb.append(view_tb)
            joint_base_loss = torch.stack(joint_losses).mean()
            total_loss = joint_base_loss
            patch_residual_weight = patch_residual_weight_at(
                joint_args, iteration, first_joint_iter, opt.iterations
            )
            if patch_residual_weight > 0.0 or tb_writer:
                patch_tokens = joint_output["gs_tokens"]
                if patch_residual_weight == 0.0:
                    patch_tokens = patch_tokens.detach()
                patch_residual_mse = patch_tokens.float().square().mean()
                weighted_patch_residual = patch_residual_weight * patch_residual_mse
                if patch_residual_weight > 0.0:
                    total_loss = total_loss + weighted_patch_residual

            if feature_icc or mr_icc:
                labels = torch.stack([regions[c.image_name] for c in joint_cameras])
                joint_output["icc_regions"] = labels[0]
                icc, stats = icc_loss(joint_output, labels.to(background.device), feature_icc, mr_icc)
                total_loss = total_loss + icc
                if tb_writer:
                    for name, value in stats.items():
                        tb_writer.add_scalar(f"icc/{name}", value.detach(), iteration)

            def mean_joint_stat(name):
                values = [stats[name] for stats in joint_tb]
                if torch.is_tensor(values[0]):
                    return torch.stack(values).mean()
                return sum(values) / len(values)

            dist_loss = mean_joint_stat("loss_dist")
            normal_loss = mean_joint_stat("loss_normal_render_depth")
            loss = mean_joint_stat("loss0")
            Ll1 = mean_joint_stat("loss_l1")
            normal_smooth_loss = mean_joint_stat("loss_normal_smooth")
            depth_smooth_loss = mean_joint_stat("loss_depth_smooth")

            viewpoint_cam = joint_cameras[0]
            render_pkg = joint_output["render_pkgs"][0]
            densification_pkgs = joint_output["render_pkgs"]
            densification_grad_scale = len(joint_cameras)
            render = joint_model.render_camera
        else:
            # Pick a random Camera using the original Ref stack semantics.
            if not viewpoint_stack:
                viewpoint_stack = scene.getTrainCameras().copy()
            viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))
            render_pkg = render(
                viewpoint_cam, gaussians, pipe, background,
                srgb=opt.srgb, opt=opt,
            )
            total_loss, tb_dict = calculate_loss(
                viewpoint_cam,
                gaussians,
                render_pkg,
                opt,
                iteration,
                enable_gt_losses=not initial_stage,
            )
            if mv_weights and render is render_surfel and iteration > joint_args.mv_loss_after_iter:
                from ref_mv.joint import MVTeacher, mv_material_loss
                if mv_teacher is None:
                    mv_teacher = MVTeacher(scene.getTrainCameras(), joint_args)
                mv_targets = mv_teacher.predict(viewpoint_cam)
                mv_total, mv_terms = mv_material_loss(render_pkg, mv_targets, mv_weights)
                if tb_writer:
                    for name, term in mv_terms.items():
                        tb_writer.add_scalar(f"mv_loss/{name}", term.detach(), iteration)
                    tb_writer.add_scalar("mv_loss/weighted_total", mv_total.detach(), iteration)
                    fraction = mv_total.detach() / total_loss.detach().clamp_min(1e-12)
                    tb_writer.add_scalar("mv_loss/fraction", fraction, iteration)
                total_loss = total_loss + mv_total
            dist_loss = tb_dict["loss_dist"]
            normal_loss = tb_dict["loss_normal_render_depth"]
            loss = tb_dict["loss0"]
            Ll1 = tb_dict["loss_l1"]
            normal_smooth_loss = tb_dict["loss_normal_smooth"]
            depth_smooth_loss = tb_dict["loss_depth_smooth"]
            densification_pkgs = [render_pkg]
            densification_grad_scale = 1

        image = render_pkg["render"]
        gt_image = viewpoint_cam.original_image.cuda()

        def get_outside_msk():
            return None if not USE_ENV_SCOPE else torch.sum((gaussians.get_xyz - ENV_CENTER[None])**2, dim=-1) > ENV_RADIUS**2
        
        if USE_ENV_SCOPE and 'refl_strength_map' in render_pkg:
            refls = gaussians.get_refl
            refl_msk_loss = refls[get_outside_msk()].mean()
            total_loss += REFL_MSK_LOSS_W * refl_msk_loss
        
        total_loss.backward()

        iter_end.record()


        with torch.no_grad():
            
            if iteration % TEST_INTERVAL == 0 or iteration == first_iter + 1 or iteration == opt.volume_render_until_iter + 1:
                save_training_vis(
                    viewpoint_cam,
                    gaussians,
                    background,
                    render,
                    pipe,
                    opt,
                    iteration,
                    initial_stage,
                    mv_targets=mv_targets,
                    joint_output=joint_output if joint_step else None,
                    joint_model=joint_model if joint_step else None,
                    joint_cameras=joint_cameras if joint_step else None,
                )

            ema_loss_for_log = 0.4 * loss + 0.6 * ema_loss_for_log
            ema_dist_for_log = 0.4 * dist_loss + 0.6 * ema_dist_for_log
            ema_normal_for_log = 0.4 * normal_loss + 0.6 * ema_normal_for_log
            ema_normal_smooth_for_log = 0.4 * normal_smooth_loss + 0.6 * ema_normal_smooth_for_log
            ema_depth_smooth_for_log = 0.4 * depth_smooth_loss + 0.6 * ema_depth_smooth_for_log
            ema_psnr_for_log = 0.4 * psnr(image, gt_image).mean().double().item() + 0.6 * ema_psnr_for_log
            if iteration % TEST_INTERVAL == 0:
                psnr_test = evaluate_psnr(scene, render, {"pipe": pipe, "bg_color": background, "opt": opt})
            if iteration % 10 == 0:
                loss_dict = {
                    "Loss": f"{ema_loss_for_log:.{5}f}",
                    "Distort": f"{ema_dist_for_log:.{5}f}",
                    "Normal": f"{ema_normal_for_log:.{5}f}",
                    "Points": f"{len(gaussians.get_xyz)}",
                    "PSNR-train": f"{ema_psnr_for_log:.{4}f}",
                    "PSNR-test": f"{psnr_test:.{4}f}"
                }
                progress_bar.set_postfix(loss_dict)
                progress_bar.update(10)
            if iteration == TOT_ITER:
                progress_bar.close()

            if tb_writer:
                tb_writer.add_scalar('train_loss_patches/dist_loss', ema_dist_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/normal_loss', ema_normal_for_log, iteration)
                if joint_step:
                    patch_residual_fraction = weighted_patch_residual / joint_base_loss.clamp_min(1e-12)
                    tb_writer.add_scalar('train_loss_patches/patch_residual_weight', patch_residual_weight, iteration)
                    tb_writer.add_scalar('train_loss_patches/patch_residual_rms', patch_residual_mse.sqrt(), iteration)
                    if joint_model.confidence is not None:
                        injected = joint_output["injected_tokens"].detach().float()
                        tb_writer.add_scalar('train_loss_patches/injected_rms',
                                             injected.square().mean().sqrt(), iteration)
                    tb_writer.add_scalar('train_loss_patches/patch_residual_loss', weighted_patch_residual, iteration)
                    tb_writer.add_scalar('train_loss_patches/patch_residual_fraction', patch_residual_fraction, iteration)

            training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end),
                            testing_iterations, scene, render, {"pipe": pipe, "bg_color": background, "opt":opt})

            if iteration in saving_iterations:
                print(f"\n[ITER {iteration}] Saving Gaussians")
                scene.save(iteration)
                if joint_model is not None:
                    from ref_mv.joint import save_joint_checkpoint
                    save_joint_checkpoint(
                        scene.model_path, iteration, joint_model, gaussians
                    )

            # [UPSTREAM Ref-Gaussian] af7691a train.py::training
            # [REF-MV MODIFICATION] Initialize this per iteration so a run loaded
            # at/after densify_until_iter does not inherit or miss stale state.
            HAS_RESET0 = False

            # Densification
            if iteration < opt.densify_until_iter and iteration != opt.volume_render_until_iter:
                for package in densification_pkgs:
                    visibility_filter = package["visibility_filter"]
                    radii = package["radii"]
                    viewspace_point_tensor = package["viewspace_points"]
                    gaussians.max_radii2D[visibility_filter] = torch.max(
                        gaussians.max_radii2D[visibility_filter],
                        radii[visibility_filter],
                    )
                    if densification_grad_scale != 1:
                        viewspace_point_tensor.grad.mul_(densification_grad_scale)
                    gaussians.add_densification_stats(
                        viewspace_point_tensor, visibility_filter
                    )

                if iteration <= opt.init_until_iter:
                    opacity_reset_intval = 3000
                    densification_interval = 100
                elif iteration <= opt.normal_prop_until_iter :
                    opacity_reset_intval = 3000
                    densification_interval = opt.densification_interval_when_prop
                else:
                    opacity_reset_intval = 3000
                    densification_interval = 100

                if iteration > opt.densify_from_iter and iteration % densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, opt.prune_opacity_threshold, scene.cameras_extent,
                                                size_threshold)

                if iteration % opacity_reset_intval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    HAS_RESET0 = True
                    outside_msk = get_outside_msk()
                    gaussians.reset_opacity0()
                    gaussians.reset_refl(exclusive_msk=outside_msk)
                if opt.opac_lr0_interval > 0 and (
                        opt.init_until_iter < iteration <= opt.normal_prop_until_iter ) and iteration % opt.opac_lr0_interval == 0:
                    gaussians.set_opacity_lr(opt.opacity_lr)
                if (opt.init_until_iter < iteration <= opt.normal_prop_until_iter ) and iteration % opt.normal_prop_interval == 0:
                    if not HAS_RESET0:
                        outside_msk = get_outside_msk()
                        gaussians.reset_opacity1(exclusive_msk=outside_msk)
                        if iteration > opt.volume_render_until_iter and opt.volume_render_until_iter > opt.init_until_iter:
                            gaussians.dist_color(exclusive_msk=outside_msk)
                            # gaussians.dist_albedo(exclusive_msk=outside_msk)

                        gaussians.reset_scale(exclusive_msk=outside_msk)
                        if opt.opac_lr0_interval > 0 and iteration != opt.normal_prop_until_iter :
                            gaussians.set_opacity_lr(0.0)
                
            if (iteration >= opt.indirect_from_iter and iteration % MESH_EXTRACT_INTERVAL == 0) or iteration == (opt.indirect_from_iter):
                if not HAS_RESET0:
                    gaussExtractor.reconstruction(scene.getTrainCameras())
                    if 'ref_real' in dataset.source_path:
                        mesh = gaussExtractor.extract_mesh_unbounded(resolution=opt.mesh_res)
                    else:
                        depth_trunc = (gaussExtractor.radius * 2.0) if opt.depth_trunc < 0  else opt.depth_trunc
                        voxel_size = (depth_trunc / opt.mesh_res) if opt.voxel_size < 0 else opt.voxel_size
                        sdf_trunc = 5.0 * voxel_size if opt.sdf_trunc < 0 else opt.sdf_trunc
                        mesh = gaussExtractor.extract_mesh_bounded(voxel_size=voxel_size, sdf_trunc=sdf_trunc, depth_trunc=depth_trunc)
                    mesh = post_process_mesh(mesh, cluster_to_keep=opt.num_cluster)
                    ply_path = os.path.join(model_path,f'test_{iteration:06d}.ply')
                    o3d.io.write_triangle_mesh(ply_path, mesh)
                    gaussians.update_mesh(mesh)

            if iteration < TOT_ITER:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)
                if patch_optimizer is not None:
                    patch_optimizer.step()
                    patch_optimizer.zero_grad(set_to_none=True)

            if iteration in checkpoint_iterations:
                print(f"\n[ITER {iteration}] Saving Checkpoint")
                torch.save((gaussians.capture(), iteration), scene.model_path + f"/chkpnt{iteration}.pth")

        iteration += 1








# ============================================================
# Utils for training


def select_render_method(iteration, opt, initial_stage):

    if initial_stage:
        render = render_initial
    elif iteration <= opt.volume_render_until_iter:
        render = render_volume
    else:   
        render = render_surfel

    return render


def set_gaussian_para(gaussians, opt, vol=False):
    gaussians.enlarge_scale = opt.enlarge_scale
    gaussians.rough_msk_thr = opt.rough_msk_thr 
    gaussians.init_roughness_value = opt.init_roughness_value
    gaussians.init_refl_value = opt.init_refl_value
    gaussians.refl_msk_thr = opt.refl_msk_thr

def reset_gaussian_para(gaussians, opt):
    gaussians.reset_ori_color()
    gaussians.reset_refl_strength(opt.init_refl_value)
    gaussians.reset_roughness(opt.init_roughness_value)
    gaussians.refl_msk_thr = opt.refl_msk_thr
    gaussians.rough_msk_thr = opt.rough_msk_thr




def _material_vis_image(tensor, normal=False):
    tensor = tensor.detach().float()
    if tensor.ndim == 3 and tensor.shape[-1] in (1, 3) and tensor.shape[0] not in (1, 3):
        tensor = tensor.permute(2, 0, 1)
    if normal:
        tensor = tensor[:3] * 0.5 + 0.5
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    if tensor.shape[0] == 1:
        tensor = tensor.repeat(3, 1, 1)
    return tensor[:3].clamp(0, 1).permute(1, 2, 0).cpu().numpy()


def save_gt_material_training_vis(viewpoint_cam, render_pkg, opt, iteration):
    names = [
        name for name in ("albedo", "metallic", "roughness", "normal", "depth")
        if getattr(opt, f"use_gt_{name}_loss")
    ]
    if not names:
        return

    map_keys = {
        # Historical renderer key; keep the experiment terminology as albedo.
        "albedo": "base_color_map",
        "metallic": "refl_strength_map",
        "roughness": "roughness_map",
        "normal": "rend_normal",
        "depth": "surf_depth",
    }
    images = []
    for name in names:
        gt = viewpoint_cam.material_gt[name].detach().float()
        pred = render_pkg[map_keys[name]].detach().float()
        if name == "normal":
            # GT is in camera space; rend_normal is in world space.
            gt = (
                gt.permute(1, 2, 0)
                @ viewpoint_cam.world_view_transform[:3, :3].T
            ).permute(2, 0, 1)
            gt = F.normalize(gt, dim=0, eps=1e-6) * 0.5 + 0.5
            pred = F.normalize(pred, dim=0, eps=1e-6) * 0.5 + 0.5
        elif name == "depth":
            valid = viewpoint_cam.material_gt_mask
            scale = gt[valid].max().clamp_min(1e-6)
            gt = gt / scale
            pred = pred / scale
        if gt.shape[0] == 1:
            gt = gt.repeat(3, 1, 1)
            pred = pred.repeat(3, 1, 1)
        images.extend([gt[:3].clamp(0, 1), pred[:3].clamp(0, 1)])

    while len(images) % 4:
        images.append(torch.zeros_like(images[0]))
    grid = make_grid(torch.stack(images), nrow=4)
    scale = max(grid.shape[-2] / 800, 1.0)
    grid = F.interpolate(
        grid[None],
        (int(grid.shape[-2] / scale), int(grid.shape[-1] / scale)),
    )[0]
    save_image(
        grid,
        os.path.join(args.visualize_path, f"{iteration:06d}_material_gt.png"),
    )


def save_material_training_vis(
        viewpoint_cam, gaussians, background, pipe, opt, iteration,
        joint_output, joint_model, joint_cameras,
    ):
    """Save Ref-only and MV-material replacement results for a joint step."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from gaussian_renderer import rasterize_surfel, shade_surfel

    rasterized = rasterize_surfel(
        viewpoint_cam,
        gaussians,
        pipe,
        background,
    )
    ref_pkg = shade_surfel(
        viewpoint_cam,
        gaussians,
        pipe,
        background,
        rasterized,
        srgb=opt.srgb,
        opt=opt,
    )
    material_maps = {
        name: values[0, 0].detach()
        for name, values in joint_output["material"].items()
    }
    mv_pkg = shade_surfel(
        viewpoint_cam,
        gaussians,
        pipe,
        background,
        rasterized,
        srgb=opt.srgb,
        opt=opt,
        material_maps=material_maps,
    )

    feature_title = "Coord Feature (1D)" if joint_model.feature_source == "coord" else "GS Feature (1D)"
    images = {
        "GT RGB": viewpoint_cam.original_image[:3],
        "Ref RGB": ref_pkg["render"],
        "MV Replaced RGB": mv_pkg["render"],
        feature_title: joint_output["feature_maps"][0],
        "Ref Albedo": ref_pkg["base_color_map"],
        "MV Albedo": mv_pkg["base_color_map"],
        "Ref Diffuse": ref_pkg["diffuse_map"],
        "MV Diffuse": mv_pkg["diffuse_map"],
        "Ref Reflection": ref_pkg["refl_strength_map"],
        "MV Metallic": mv_pkg["refl_strength_map"],
        "Ref Specular": ref_pkg["specular_map"],
        "MV Specular": mv_pkg["specular_map"],
        "Ref Roughness": ref_pkg["roughness_map"],
        "MV Roughness": mv_pkg["roughness_map"],
        "Depth": visualize_depth(ref_pkg["surf_depth"]),
        "Normal": ref_pkg["surf_normal"],
    }
    layout = [
        ["GT RGB", "Ref RGB", "MV Replaced RGB", feature_title],
        ["Ref Albedo", "MV Albedo", "Ref Diffuse", "MV Diffuse"],
        ["Ref Reflection", "MV Metallic", "Ref Specular", "MV Specular"],
        ["Ref Roughness", "MV Roughness", "Depth", "Normal"],
    ]

    if "icc_regions" in joint_output:
        layout[0][3] = "SAM Regions"

    fig = Figure(figsize=(16, 12))
    FigureCanvasAgg(fig)
    axes = fig.subplots(4, 4)
    fig.suptitle(f"iteration {iteration} | Ref vs MV material", fontsize=14)
    for row, names in enumerate(layout):
        for col, name in enumerate(names):
            axes[row, col].axis("off")
            if name == "SAM Regions":
                from matplotlib import colormaps
                ids = joint_output["icc_regions"].numpy()
                colors = colormaps["turbo"]((ids * 0.618033989) % 1)
                colors[ids == 0, :3] = 0
                axes[row, col].set_title(name, fontsize=10, pad=5)
                axes[row, col].imshow(colors, interpolation="nearest")
            elif name == feature_title:
                if images[name].shape[0] != 1:
                    axes[row, col].imshow(
                        torch.zeros_like(images[name][0], device="cpu"),
                        cmap="gray", vmin=0, vmax=1,
                    )
                    continue
                feature = images[name][0].detach().float().cpu()
                scale = torch.quantile(feature.abs().flatten(), 0.99).item()
                scale = max(scale, 1e-8)
                axes[row, col].set_title(
                    f"{name} | min {feature.min():.3g}, max {feature.max():.3g}",
                    fontsize=10,
                    pad=5,
                )
                axes[row, col].imshow(
                    feature.numpy(), cmap="coolwarm", vmin=-scale, vmax=scale
                )
            else:
                axes[row, col].set_title(name, fontsize=10, pad=5)
                mode = name == "Normal"
                axes[row, col].imshow(_material_vis_image(images[name], normal=mode))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(args.visualize_path, f"{iteration:06d}_material.png"), dpi=150)

    input_images = torch.stack([camera.original_image[:3] for camera in joint_cameras])
    zero_features = torch.zeros_like(joint_output["feature_maps"])
    zero_tokens = joint_model.gs_patch_embed(zero_features).flatten(2).transpose(1, 2)
    init_material = joint_model.predict_material(
        input_images.unsqueeze(0), zero_tokens.unsqueeze(0),
    )
    save_mv_comparison(
        viewpoint_cam, iteration, {k: v[0, 0] for k, v in init_material.items()},
        {k: v[0, 0] for k, v in joint_output["material"].items()}, mv_pkg, "MV",
    )


def save_mv_comparison(viewpoint_cam, iteration, init_material, current_material, mv_pkg, label):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from utils.camera_utils import material_gt_for_preview

    gt_names = ("albedo", "metallic", "roughness")
    gt_material = material_gt_for_preview(viewpoint_cam, gt_names)
    comparison_images = [
        [("GT RGB", viewpoint_cam.original_image[:3])]
        + [(f"GT {name.title()}", gt_material.get(name)) for name in gt_names],
        [
            ("Input RGB", viewpoint_cam.original_image[:3]),
            ("Init MV Albedo", init_material["albedo"]),
            ("Init MV Metallic", init_material["metallic"]),
            ("Init MV Roughness", init_material["roughness"]),
        ],
        [
            ("Current Render RGB", mv_pkg["render"]),
            (f"Current {label} Albedo", current_material["albedo"]),
            (f"Current {label} Metallic", current_material["metallic"]),
            (f"Current {label} Roughness", current_material["roughness"]),
        ],
    ]
    fig = Figure(figsize=(16, 12))
    FigureCanvasAgg(fig)
    axes = fig.subplots(3, 4, squeeze=False)
    fig.suptitle(f"iteration {iteration} | MVInverse init vs current", fontsize=14)
    for row, row_images in enumerate(comparison_images):
        for col, (name, image) in enumerate(row_images):
            axis = axes[row, col]
            axis.axis("off")
            axis.set_title(name, fontsize=10, pad=5)
            if image is not None:
                axis.imshow(_material_vis_image(image))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(
        os.path.join(args.visualize_path, f"{iteration:06d}_mvinverse_init.png"),
        dpi=150,
    )


def save_training_vis(
        viewpoint_cam,
        gaussians,
        background,
        render_fn,
        pipe,
        opt,
        iteration,
        initial_stage,
        joint_output=None,
        joint_model=None,
        joint_cameras=None,
        mv_targets=None,
    ):
    with torch.no_grad():
        render_pkg = render_fn(viewpoint_cam, gaussians, pipe, background, srgb=opt.srgb, opt=opt)

        if not initial_stage:
            gt_material_names = [
                name for name in ("albedo", "metallic", "roughness")
                if getattr(opt, f"use_gt_{name}_loss")
            ]
            gt_render_pkg = render_pkg
            if gt_material_names and "base_color_map" not in gt_render_pkg:
                # Material GT visualization is only valid after the initial stage.
                gt_render_pkg = render_surfel(
                    viewpoint_cam, gaussians, pipe, background, srgb=opt.srgb, opt=opt
                )
            save_gt_material_training_vis(viewpoint_cam, gt_render_pkg, opt, iteration)

        error_map = torch.abs(viewpoint_cam.original_image.cuda() - render_pkg["render"])

        if initial_stage:
            visualization_list = [
                viewpoint_cam.original_image.cuda(),
                render_pkg["render"], 
                render_pkg["rend_alpha"].repeat(3, 1, 1),
                visualize_depth(render_pkg["surf_depth"]),  
                render_pkg["rend_normal"] * 0.5 + 0.5, 
                render_pkg["surf_normal"] * 0.5 + 0.5, 
                error_map 
            ]

        elif iteration <= opt.volume_render_until_iter:
            visualization_list = [
                viewpoint_cam.original_image.cuda(),  
                render_pkg["render"], 
                render_pkg["base_color_map"], 
                render_pkg["diffuse_map"],      
                render_pkg["specular_map"],  
                render_pkg["refl_strength_map"].repeat(3, 1, 1),  
                render_pkg["roughness_map"].repeat(3, 1, 1),
                render_pkg["rend_alpha"].repeat(3, 1, 1),  
                visualize_depth(render_pkg["surf_depth"]), 
                render_pkg["rend_normal"] * 0.5 + 0.5,  
                render_pkg["surf_normal"] * 0.5 + 0.5, 
                error_map
            ]
            if opt.indirect:
                visualization_list += [
                    render_pkg["visibility"].repeat(3, 1, 1),
                    render_pkg["direct_light"],
                    render_pkg["indirect_light"],
                ]

        else:
            visualization_list = [
                viewpoint_cam.original_image.cuda(),  
                render_pkg["render"],  
                render_pkg["base_color_map"],  
                render_pkg["diffuse_map"],
                render_pkg["specular_map"],
                render_pkg["refl_strength_map"].repeat(3, 1, 1),  
                render_pkg["roughness_map"].repeat(3, 1, 1),
                render_pkg["rend_alpha"].repeat(3, 1, 1),  
                visualize_depth(render_pkg["surf_depth"]),  
                render_pkg["rend_normal"] * 0.5 + 0.5,  
                render_pkg["surf_normal"] * 0.5 + 0.5,  
                error_map, 
            ]
  

        grid = torch.stack(visualization_list, dim=0)
        grid = make_grid(grid, nrow=4)
        scale = grid.shape[-2] / 800
        grid = F.interpolate(grid[None], (int(grid.shape[-2] / scale), int(grid.shape[-1] / scale)))[0]
        save_image(grid, os.path.join(args.visualize_path, f"{iteration:06d}.png"))

        if not initial_stage:
            if opt.volume_render_until_iter > opt.init_until_iter and iteration <= opt.volume_render_until_iter:
                env_dict = gaussians.render_env_map_2() 
            else:
                env_dict = gaussians.render_env_map()

            grid = [
                env_dict["env1"].permute(2, 0, 1),
                env_dict["env2"].permute(2, 0, 1),
            ]
            grid = make_grid(grid, nrow=1, padding=10)
            save_image(grid, os.path.join(args.visualize_path, f"{iteration:06d}_env.png"))

        if mv_targets is not None:
            from ref_mv.joint import MV_MAPS
            current = {k: render_pkg[v] for k, v in MV_MAPS.items()}
            save_mv_comparison(viewpoint_cam, iteration, mv_targets, current, render_pkg, "Ref")
        if joint_output is not None:
            save_material_training_vis(
                viewpoint_cam,
                gaussians,
                background,
                pipe,
                opt,
                iteration,
                joint_output,
                joint_model,
                joint_cameras,
            )

      
NORM_CONDITION_OUTSIDE = False
def prepare_output_and_logger():    
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))
    args.visualize_path = os.path.join(args.model_path, "visualize")
    
    os.makedirs(args.visualize_path, exist_ok=True)
    print("Visualization folder: {}".format(args.visualize_path))
    
    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

@torch.no_grad()
def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene : Scene, renderFunc, renderkwargs):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/reg_loss', Ll1, iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss, iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)
        tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)

    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras' : scene.getTestCameras()}, 
                              {'name': 'train', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(tqdm(config['cameras'])):
                    render_pkg = renderFunc(viewpoint, scene.gaussians, **renderkwargs)
                    image = torch.clamp(render_pkg["render"], 0.0, 1.0)
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if tb_writer and (idx < 5):
                        from utils.general_utils import colormap
                        depth = render_pkg["surf_depth"]
                        norm = depth.max()
                        depth = depth / norm
                        depth = colormap(depth.cpu().numpy()[0], cmap='turbo')
                        tb_writer.add_images(config['name'] + "_view_{}/depth".format(viewpoint.image_name), depth[None], global_step=iteration)
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name), image[None], global_step=iteration)

                        try:
                            rend_alpha = render_pkg['rend_alpha']
                            rend_normal = render_pkg["rend_normal"] * 0.5 + 0.5
                            surf_normal = render_pkg["surf_normal"] * 0.5 + 0.5
                            tb_writer.add_images(config['name'] + "_view_{}/rend_normal".format(viewpoint.image_name), rend_normal[None], global_step=iteration)
                            tb_writer.add_images(config['name'] + "_view_{}/surf_normal".format(viewpoint.image_name), surf_normal[None], global_step=iteration)
                            tb_writer.add_images(config['name'] + "_view_{}/rend_alpha".format(viewpoint.image_name), rend_alpha[None], global_step=iteration)

                            rend_dist = render_pkg["rend_dist"]
                            rend_dist = colormap(rend_dist.cpu().numpy()[0])
                            tb_writer.add_images(config['name'] + "_view_{}/rend_dist".format(viewpoint.image_name), rend_dist[None], global_step=iteration)
                        except:
                            pass

                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), gt_image[None], global_step=iteration)

                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()

                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)

        torch.cuda.empty_cache()

@torch.no_grad()
def evaluate_psnr(scene, renderFunc, renderkwargs):
    psnr_test = 0.0
    torch.cuda.empty_cache()
    if len(scene.getTestCameras()):
        for viewpoint in scene.getTestCameras():
            render_pkg = renderFunc(viewpoint, scene.gaussians, **renderkwargs)
            image = torch.clamp(render_pkg["render"], 0.0, 1.0)
            gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
            psnr_test += psnr(image, gt_image).mean().double()

        psnr_test /= len(scene.getTestCameras())
        
    torch.cuda.empty_cache()
    return psnr_test





# ============================================================================
# Main function


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[10000,20000,30000,40000,50000,60000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    parser.add_argument(
        "--experiment_name",
        type=str,
        default="ref",
        help="Short label used after the automatic timestamp in the output folder",
    )
    args = parser.parse_args(sys.argv[1:])
    if (
        not args.experiment_name.strip()
        or args.experiment_name in {".", ".."}
        or "/" in args.experiment_name
        or "\\" in args.experiment_name
    ):
        parser.error("--experiment_name must be a non-empty folder name without path separators")
    args.save_iterations.append(args.iterations)
    args.test_iterations = args.test_iterations + [i for i in range(10000, args.iterations+1, 5000)]
    args.test_iterations.append(args.volume_render_until_iter)

    
    if not args.model_path:
        # 获取当前时间并格式化为精确到分钟
        current_time = datetime.now().strftime('%Y%m%d_%H%M%S')
        # Keep the dataset as the parent directory; name this run with its label.
        last_subdir = os.path.basename(os.path.normpath(args.source_path))

        args.model_path = os.path.join(
            "./output/", f"{last_subdir}/",
            f"{current_time}-{args.experiment_name.strip()}"
        )

    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Start GUI server, configure and run training
    # network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.model_path)

    # All done
    print("\nTraining complete.")
