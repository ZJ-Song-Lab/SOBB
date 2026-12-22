import jittor as jt
import copy
import inspect
import numpy as np
import jittor.nn as nn
from sobb.utils.registry import BOXES, MODELS, build_from_cfg, BACKBONES, HEADS, NECKS, ROI_EXTRACTORS
from sobb.ops.bbox_transforms import bbox2roi, gt_mask_bp_obbs_list, roi2droi, choose_best_Rroi_batch, dbbox2roi, dbbox2result
from sobb.models.boxes.sobb_ops import dbbox_decode, sobbb_decode_both

@MODELS.register_module()
class RoITransformer(nn.Module):
    def __init__(self,
                 backbone,
                 neck=None,
                 rpn_head=None,
                 bbox_roi_extractor=None,
                 bbox_head=None,
                 rbbox_roi_extractor=None,
                 rbbox_head=None,
                 train_cfg=None,
                 test_cfg=None,
                 pretrained=None):
        super(RoITransformer, self).__init__()

        self.backbone = build_from_cfg(backbone, BACKBONES)
        self.neck = build_from_cfg(neck, NECKS)
        self.rpn_head = build_from_cfg(rpn_head, HEADS)
        self.bbox_roi_extractor = build_from_cfg(bbox_roi_extractor, ROI_EXTRACTORS)
        self.bbox_head = build_from_cfg(bbox_head, HEADS)
        self.rbbox_roi_extractor = build_from_cfg(rbbox_roi_extractor, ROI_EXTRACTORS)
        self.rbbox_head = build_from_cfg(rbbox_head, HEADS)

        self.train_cfg = train_cfg
        self.test_cfg = test_cfg

    def execute_train(self, images, targets=None):
        self.backbone.train()

        image_meta = []
        gt_labels = []
        gt_bboxes = []
        gt_bboxes_ignore = []
        gt_obbs = []
        for target in targets:
            meta = dict(
                ori_shape = target['ori_img_size'],
                img_shape = target['img_size'],
                pad_shape = target['pad_shape'],
                img_file = target['img_file'],
                to_bgr = target['to_bgr'],
                scale_factor = target['scale_factor']
            )
            image_meta.append(meta)
            gt_bboxes.append(target['hboxes'])
            gt_labels.append(target['labels'])
            gt_bboxes_ignore.append(target['hboxes_ignore'])
            gt_obbs.append(target['rboxes'])

        losses = dict()
        features = self.backbone(images)
        if(self.neck):
            features = self.neck(features)
        rpn_outs = self.rpn_head(features)
        rpn_loss_inputs = rpn_outs + (gt_bboxes, image_meta,
                                        self.train_cfg.rpn)
        rpn_losses = self.rpn_head.loss(*rpn_loss_inputs, gt_bboxes_ignore=gt_bboxes_ignore)
        losses.update(rpn_losses)

        proposal_cfg = self.train_cfg.get('rpn_proposal',
                                            self.test_cfg.rpn)
        proposal_inputs = rpn_outs + (image_meta, proposal_cfg)
        proposal_list = self.rpn_head.get_bboxes(*proposal_inputs)

        bbox_assigner = build_from_cfg(self.train_cfg.rcnn[0].assigner, BOXES)
        bbox_sampler = build_from_cfg(self.train_cfg.rcnn[0].sampler, BOXES) #ingnored: context=self
        num_imgs = images.shape[0]
        if gt_bboxes_ignore is None:
            gt_bboxes_ignore = [None for _ in range(num_imgs)]
        sampling_results = []

        for proposal, gt_bbox, gt_bbox_ignore, gt_label in zip(proposal_list, gt_bboxes, gt_bboxes_ignore, gt_labels):
            assign_result = bbox_assigner.assign(
                proposal[:,:4], gt_bbox, gt_bbox_ignore, gt_label
            )
            sampling_result = bbox_sampler.sample(
                assign_result, proposal, gt_bbox, gt_label  
            )
            sampling_results.append(sampling_result)

        rois = bbox2roi([res.bboxes for res in sampling_results])
        bbox_feats = self.bbox_roi_extractor(
            features[:self.bbox_roi_extractor.num_inputs], rois)
        cls_score, bbox_pred = self.bbox_head(bbox_feats)

        rbbox_targets = self.bbox_head.get_target(
            sampling_results, gt_obbs, gt_labels, self.train_cfg.rcnn[0])
        loss_bbox = self.bbox_head.loss(cls_score, bbox_pred, *rbbox_targets)
        for name, value in loss_bbox.items():
            losses['s{}.{}'.format(0, name)] = (value)

        pos_is_gts = [res.pos_is_gt for res in sampling_results]
        roi_labels = rbbox_targets[0]

        with jt.no_grad():
            rotated_proposal_list = self.bbox_head.refine_rbboxes(
                roi2droi(rois), roi_labels, bbox_pred, pos_is_gts, image_meta
            )

        rcnn_cfg = self.train_cfg.rcnn[1]
        bbox_assigner = build_from_cfg(rcnn_cfg.assigner, BOXES)
        bbox_sampler = build_from_cfg(rcnn_cfg.sampler, BOXES)
        assign_params = inspect.signature(bbox_assigner.assign).parameters
        need_prediction = ('pred_s' in assign_params) or ('pred_boxes' in assign_params)
        pred_s_per_image = [None] * len(rotated_proposal_list)
        pred_boxes_per_image = [None] * len(rotated_proposal_list)

        if (need_prediction and len(rotated_proposal_list) > 0 and
                getattr(self.rbbox_head, 'use_scorer', False)):
            rrois_all = dbbox2roi(rotated_proposal_list)
            rrois_all_feat = rrois_all.clone()
            rrois_all_feat[:, 3] *= self.rbbox_roi_extractor.w_enlarge
            rrois_all_feat[:, 4] *= self.rbbox_roi_extractor.h_enlarge
            with jt.no_grad():
                feats_all = self.rbbox_roi_extractor(
                    features[:self.rbbox_roi_extractor.num_inputs], rrois_all_feat)
                _, pred_all = self.rbbox_head(feats_all, rrois_all)
            num_cls = getattr(self.rbbox_head, 'num_classes', 1)
            offset = 0
            for img_idx, proposal in enumerate(rotated_proposal_list):
                n = proposal.shape[0]
                if n == 0:
                    continue
                pred_i = pred_all[offset:offset + n]
                if (not getattr(self.rbbox_head, 'reg_class_agnostic', True) and
                        pred_i.shape[1] == 7 * num_cls):
                    fg_idx = 1 if num_cls > 1 else 0
                    pred_fg = pred_i[:, fg_idx * 7:(fg_idx + 1) * 7]
                else:
                    pred_fg = pred_i[:, :7]
                t_s = jt.clamp(jt.sigmoid(pred_fg[:, 4]), 1e-6, 1.0 - 1e-6)
                pred_s_per_image[img_idx] = (1.0 - t_s).detach()
                pred_boxes_per_image[img_idx] = dbbox_decode(
                    proposal, pred_fg,
                    means=list(self.rbbox_head.bbox_coder.means),
                    stds=list(self.rbbox_head.bbox_coder.stds)).detach()
                offset += n

        sampling_results = []
        for img_idx, (rotated_proposal, gt_obb, gt_bbox_ignore, gt_label) in enumerate(
                zip(rotated_proposal_list, gt_obbs, gt_bboxes_ignore, gt_labels)):
            gt_obbs_best_roi = jt.array(choose_best_Rroi_batch(gt_obb))
            assign_kwargs = {}
            if 'pred_s' in assign_params and pred_s_per_image[img_idx] is not None:
                assign_kwargs['pred_s'] = pred_s_per_image[img_idx]
            if 'pred_boxes' in assign_params and pred_boxes_per_image[img_idx] is not None:
                assign_kwargs['pred_boxes'] = pred_boxes_per_image[img_idx]
            if 'num_level_bboxes' in assign_params:
                assign_result = bbox_assigner.assign(
                    rotated_proposal, [rotated_proposal.shape[0]], gt_obbs_best_roi,
                    gt_bbox_ignore, gt_label, **assign_kwargs)
            else:
                assign_result = bbox_assigner.assign(
                    rotated_proposal, gt_obbs_best_roi, gt_bbox_ignore, gt_label,
                    **assign_kwargs)
            sampling_result = bbox_sampler.sample(
                assign_result, rotated_proposal, gt_obbs_best_roi, gt_label)
            sampling_results.append(sampling_result)

        rrois = dbbox2roi([res.bboxes for res in sampling_results])
        rrois_feat = rrois.clone()
        rrois_feat[:, 3] *= self.rbbox_roi_extractor.w_enlarge
        rrois_feat[:, 4] *= self.rbbox_roi_extractor.h_enlarge
        rbbox_feats = self.rbbox_roi_extractor(
            features[:self.rbbox_roi_extractor.num_inputs], rrois_feat)
        cls_score, rbbox_pred = self.rbbox_head(rbbox_feats, rrois)
        rbbox_targets = self.rbbox_head.get_target_rbbox(
            sampling_results, gt_obbs, gt_labels, rcnn_cfg)

        paired = None
        if self.rbbox_head.lambda_cons > 0 and hasattr(self.rbbox_head, 'candidate_scorer_fc'):
            paired = self._paired_consistency_inputs(
                features, rrois, rbbox_pred, rbbox_targets[0])
        loss_rbbox = self.rbbox_head.loss(
            cls_score, rbbox_pred, *rbbox_targets, paired=paired)
        for name, value in loss_rbbox.items():
            losses['s{}.{}'.format(1, name)] = value
        return losses

    def _paired_consistency_inputs(self, features, rrois, rbbox_pred, labels):
        """Build the weakly perturbed view for candidate-set consistency (Eq. 30)."""
        pos_inds = labels > 0
        if not pos_inds.any():
            return None
        rrois_pos = rrois[pos_inds]
        n_pos = rrois_pos.shape[0]
        num_cls = getattr(self.rbbox_head, 'num_classes', 1)

        def _select_label_group(pred, lab):
            if (not getattr(self.rbbox_head, 'reg_class_agnostic', True) and
                    pred.shape[1] == 7 * num_cls):
                cls_ids = jt.arange(num_cls).reshape(1, num_cls)
                mask = (lab.reshape(-1, 1) == cls_ids).float()
                grouped = pred.reshape(pred.shape[0], num_cls, 7) * mask.unsqueeze(2)
                return grouped.sum(dim=1)
            return pred[:, :7]

        # Draw one perturbation per positive RoI: rotation, translation, or gamma.
        u = jt.rand((n_pos,))
        kind = jt.floor(u * 3.0).int()
        is_rot = (kind == 0).float()
        is_trans = (kind == 1).float()
        is_gamma = (kind == 2).float()
        rot = (jt.rand((n_pos,)) - 0.5) * (2.0 * np.pi / 60.0) * is_rot
        trans = (jt.rand((n_pos, 2)) - 0.5) * 4.0 * is_trans.unsqueeze(1)

        rrois_pert = rrois_pos.clone()
        rrois_pert[:, 1] = rrois_pert[:, 1] + trans[:, 0]
        rrois_pert[:, 2] = rrois_pert[:, 2] + trans[:, 1]
        rrois_pert[:, 5] = rrois_pert[:, 5] + rot

        rrois_pert_feat = rrois_pert.clone()
        rrois_pert_feat[:, 3] *= self.rbbox_roi_extractor.w_enlarge
        rrois_pert_feat[:, 4] *= self.rbbox_roi_extractor.h_enlarge
        feats_pert = self.rbbox_roi_extractor(
            features[:self.rbbox_roi_extractor.num_inputs], rrois_pert_feat)

        # Gamma(shape=100, scale=0.01) noise with unit mean for the photometric case.
        z = jt.randn(feats_pert.shape)
        k = 100.0
        gamma_noise = jt.maximum(
            1.0 - 1.0 / (9.0 * k) + z / (3.0 * np.sqrt(k)), 1e-3).pow(3.0)
        gamma_mask = is_gamma.reshape(n_pos, 1, 1, 1)
        feats_pert = feats_pert * (1.0 - gamma_mask + gamma_mask * gamma_noise)

        _, pred_pert = self.rbbox_head(feats_pert, rrois_pert)
        pred_pert = _select_label_group(pred_pert, labels[pos_inds])
        pert_logits = pred_pert[:, 5:7]

        ax = rrois_pos[:, 1]
        ay = rrois_pos[:, 2]
        aw = rrois_pert[:, 3]
        ah = rrois_pert[:, 4]
        aa = rrois_pert[:, 5]
        cos_a = jt.abs(jt.cos(aa))
        sin_a = jt.abs(jt.sin(aa))
        hbb_pert = jt.stack([
            rrois_pert[:, 1], rrois_pert[:, 2],
            aw * cos_a + ah * sin_a, aw * sin_a + ah * cos_a], dim=1)
        cand1_p, cand2_p = sobbb_decode_both(
            hbb_pert, pred_pert,
            means=list(self.rbbox_head.bbox_coder.means),
            stds=list(self.rbbox_head.bbox_coder.stds))

        # Inverse geometric transform T^{-1} on predicted candidates.
        neg_rot = -rot
        cos_r = jt.cos(neg_rot)
        sin_r = jt.sin(neg_rot)
        for cand in (cand1_p, cand2_p):
            vx = cand[:, 0] - ax
            vy = cand[:, 1] - ay
            cand[:, 0] = cand[:, 0] - trans[:, 0]
            cand[:, 1] = cand[:, 1] - trans[:, 1]
            rvx = vx * cos_r - vy * sin_r
            rvy = vx * sin_r + vy * cos_r
            cand[:, 0] = (ax + rvx) * is_rot + cand[:, 0] * (1.0 - is_rot)
            cand[:, 1] = (ay + rvy) * is_rot + cand[:, 1] * (1.0 - is_rot)
            cand[:, 4] = cand[:, 4] + neg_rot
        return {
            'logits': pert_logits,
            'cand1': cand1_p.detach(),
            'cand2': cand2_p.detach(),
        }

    def execute_test(self, images, targets=None, rescale=False):
        '''
        Args:
            images (jt.Var): image tensors, shape is [N,C,H,W]
            targets (list[dict]): targets for each image
        Rets:
            losses (dict): losses
        '''
        img_meta = []
        img_shape = []
        scale_factor = []
        for target in targets:
            ori_img_size = target['ori_img_size']
            meta = dict(
                ori_shape = ori_img_size,
                img_shape = ori_img_size,
                pad_shape = ori_img_size,
                scale_factor = target['scale_factor'],
                img_file = target['img_file']
            )
            img_meta.append(meta)
            img_shape.append(target['img_size'])
            scale_factor.append(target['scale_factor'])
        x = self.backbone(images)
        if(self.neck):
            x = self.neck(x)

        rpn_outs = self.rpn_head(x)
        proposal_inputs = rpn_outs + (img_meta, self.test_cfg.rpn)
        proposal_list = self.rpn_head.get_bboxes(*proposal_inputs)

        rois = bbox2roi(proposal_list)
        roi_feats = self.bbox_roi_extractor(
            x[:len(self.bbox_roi_extractor.featmap_strides)], rois)
        cls_score, bbox_pred = self.bbox_head(roi_feats)

        bbox_label = jt.argmax(cls_score, dim=1)[0]
        rrois = self.bbox_head.regress_by_class_rbbox(roi2droi(rois), bbox_label, bbox_pred,
                                                      img_meta[0])
        rrois_enlarge = copy.deepcopy(rrois)
        rrois_enlarge[:, 3] = rrois_enlarge[:, 3] * self.rbbox_roi_extractor.w_enlarge
        rrois_enlarge[:, 4] = rrois_enlarge[:, 4] * self.rbbox_roi_extractor.h_enlarge
        rbbox_feats = self.rbbox_roi_extractor(
            x[:len(self.rbbox_roi_extractor.featmap_strides)], rrois_enlarge)
        rcls_score, rbbox_pred = self.rbbox_head(rbbox_feats, rrois)
        det_rbboxes, det_labels = self.rbbox_head.get_bboxes(
            rrois,
            rcls_score,
            rbbox_pred,
            img_meta,
            self.test_cfg.rcnn,
            rescale=rescale)

        rbbox_results = dbbox2result(det_rbboxes, det_labels,
                                     self.rbbox_head.num_classes)
        return [rbbox_results]
    def execute(self, images, targets=None):
        if self.is_training():
            return self.execute_train(images, targets)
        else:
            return self.execute_test(images, targets)
