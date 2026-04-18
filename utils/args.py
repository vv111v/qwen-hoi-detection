import argparse
import numpy as np

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weight-decay', default=1e-4, type=float)
    parser.add_argument('--lr-drop', default=10, type=int)
    parser.add_argument('--clip-max-norm', default=0.1, type=float)
    parser.add_argument('--backbone', default='resnet50', type=str)
    parser.add_argument('--dilation', action='store_true')
    parser.add_argument('--amp', action='store_true')
    parser.add_argument('--amp_dtype', default='fp16', type=str, choices=['fp16', 'bf16'],
                        help='AMP autocast dtype. bf16 is usually more numerically stable than fp16')
    parser.add_argument('--position-embedding', default='sine', type=str, choices=('sine', 'learned'))


    parser.add_argument('--repr-dim', default=512, type=int)
    parser.add_argument('--hidden-dim', default=256, type=int)
    parser.add_argument('--enc-layers', default=6, type=int)
    parser.add_argument('--dec-layers', default=6, type=int)
    parser.add_argument('--dim-feedforward', default=2048, type=int)
    parser.add_argument('--dropout', default=0.1, type=float)
    parser.add_argument('--nheads', default=8, type=int)
    parser.add_argument('--num-queries', default=100, type=int)
    parser.add_argument('--pre-norm', action='store_true')

    parser.add_argument('--no-aux-loss', dest='aux_loss', action='store_false')
    parser.add_argument('--set-cost-class', default=1, type=float)
    parser.add_argument('--set-cost-bbox', default=5, type=float)
    parser.add_argument('--set-cost-giou', default=2, type=float)
    parser.add_argument('--bbox-loss-coef', default=5, type=float)
    parser.add_argument('--giou-loss-coef', default=2, type=float)
    parser.add_argument('--eos-coef', default=0.1, type=float,
                        help="Relative classification weight of the no-object class")


    # training parameters
    parser.add_argument('--cache', action='store_true')
    parser.add_argument('--box-score-thresh', default=0.2, type=float)
    parser.add_argument('--fg-iou-thresh', default=0.5, type=float)
    parser.add_argument('--min-instances', default=3, type=int)
    parser.add_argument('--max-instances', default=15, type=int)

    # add CLIP model resenet
    # parser.add_argument('--clip_dir', default='./checkpoints/pretrained_clip/RN50.pt', type=str)
    # parser.add_argument('--clip_visual_layers', default=[3, 4, 6, 3], type=list)
    # parser.add_argument('--clip_visual_output_dim', default=1024, type=int)
    # parser.add_argument('--clip_visual_input_resolution', default=1344, type=int)
    # parser.add_argument('--clip_visual_width', default=64, type=int)
    # parser.add_argument('--clip_visual_patch_size', default=64, type=int)
    # parser.add_argument('--clip_text_output_dim', default=1024, type=int)
    # parser.add_argument('--clip_text_transformer_width', default=512, type=int)
    # parser.add_argument('--clip_text_transformer_heads', default=8, type=int)
    # parser.add_argument('--clip_text_transformer_layers', default=12, type=int)
    # parser.add_argument('--clip_text_context_length', default=13, type=int)

    #### add CLIP vision transformer

    ### ViT-L/14@336px START: emb_dim: 768
    # >>> vision_width: 1024,  vision_patch_size(conv's kernel-size&&stride-size): 14,
    # >>> vision_layers(#layers in vision-transformer): 24 ,  image_resolution:336;
    # >>> transformer_width:768, transformer_layers: 12, transformer_heads:12
    parser.add_argument('--clip_visual_layers_vit', default=24, type=list)
    parser.add_argument('--clip_visual_output_dim_vit', default=768, type=int)
    parser.add_argument('--clip_visual_input_resolution_vit', default=336, type=int)
    parser.add_argument('--clip_visual_width_vit', default=1024, type=int)
    parser.add_argument('--clip_visual_patch_size_vit', default=14, type=int)

    # parser.add_argument('--clip_text_output_dim_vit', default=512, type=int)
    parser.add_argument('--clip_text_transformer_width_vit', default=768, type=int)
    parser.add_argument('--clip_text_transformer_heads_vit', default=12, type=int)
    parser.add_argument('--clip_text_transformer_layers_vit', default=12, type=int)
    # ---END----ViT-L/14@336px----END----

    ### ViT-B-16 START
    # parser.add_argument('--clip_visual_layers_vit', default=12, type=list)
    # parser.add_argument('--clip_visual_output_dim_vit', default=512, type=int)
    # parser.add_argument('--clip_visual_input_resolution_vit', default=224, type=int)
    # parser.add_argument('--clip_visual_width_vit', default=768, type=int)
    # parser.add_argument('--clip_visual_patch_size_vit', default=16, type=int)

    # # parser.add_argument('--clip_text_output_dim_vit', default=512, type=int)
    # parser.add_argument('--clip_text_transformer_width_vit', default=512, type=int)
    # parser.add_argument('--clip_text_transformer_heads_vit', default=8, type=int)
    # parser.add_argument('--clip_text_transformer_layers_vit', default=12, type=int)
    # ---END----ViT-B-16-----END-----
    parser.add_argument('--clip_text_context_length_vit', default=77, type=int) # 13 -77

    parser.add_argument('--feat_mask_type', type=int, default=0,) # 0: dropout(random mask); 1: None

    parser.add_argument('--repeat_factor_sampling', default=False, type=lambda x: (str(x).lower() == 'true'),
                        help='apply repeat factor sampling to increase the rate at which tail categories are observed')

    parser.add_argument('--dataset_file', default='coco')

    ## **************** arguments for deformable detr **************** ##
    parser.add_argument('--d_detr', default=False, type=lambda x: (str(x).lower() == 'true'),)
    parser.add_argument('--lr_backbone', default=2e-5, type=float)
    # * Segmentation
    parser.add_argument('--masks', action='store_true',
                        help="Train segmentation head if the flag is provided")
    # Variants of Deformable `DETR`
    parser.add_argument('--with_box_refine', default=False, action='store_true')
    parser.add_argument('--two_stage', default=False, action='store_true')
    # Model parameters
    parser.add_argument('--frozen_weights', type=str, default=None,
                        help="Path to the pretrained model. If set, only the mask head will be trained")
    # * Backbone
    parser.add_argument('--position_embedding', default='sine', type=str, choices=('sine', 'learned'),
                        help="Type of positional embedding to use on top of the image features")
    parser.add_argument('--position_embedding_scale', default=2 * np.pi, type=float,
                        help="position / size * scale")
    parser.add_argument('--num_feature_levels', default=4, type=int, help='number of feature levels')
    # * Transformer
    parser.add_argument('--dec_n_points', default=4, type=int)
    parser.add_argument('--enc_n_points', default=4, type=int)
    # * Loss coefficients
    parser.add_argument('--mask_loss_coef', default=1, type=float)
    parser.add_argument('--dice_loss_coef', default=1, type=float)
    parser.add_argument('--cls_loss_coef', default=2, type=float)
    parser.add_argument('--bbox_loss_coef', default=5, type=float)
    parser.add_argument('--giou_loss_coef', default=2, type=float)
    parser.add_argument('--focal_alpha', default=0.25, type=float)


    ## **************** arguments for deformable detr **************** ##


    parser.add_argument('--lr-head', default=1e-3, type=float)
    parser.add_argument('--lr-vit', default=1e-3, type=float)

    parser.add_argument('--zs', action='store_true') ## zero-shot
    parser.add_argument('--zs_type', type=str, default='rare_first', choices=['rare_first', 'non_rare_first', 'unseen_verb', 'uc0', 'uc1', 'uc2', 'uc3', 'uc4','unseen_object'])

    parser.add_argument('--dataset', default='hicodet', type=str)
    parser.add_argument('--partitions', nargs='+', default=['train2015', 'test2015'], type=str)
    parser.add_argument('--num_classes', type=int, default=117,)
    parser.add_argument('--data-root', default='./hicodet')


    parser.add_argument('--epochs', default=20, type=int)
    parser.add_argument('--batch-size', default=8, type=int)
    parser.add_argument('--num-workers', default=2, type=int)
    parser.add_argument('--eval', action='store_true')

    parser.add_argument('--clip_dir_vit', default='./checkpoints/pretrained_clip/ViT-B-16.pt', type=str)
    parser.add_argument('--pretrained', default='', help='Path to a pretrained detector')
    parser.add_argument('--resume', default='', help='Resume from a model')
    parser.add_argument('--output-dir', default='checkpoints')


    parser.add_argument('--use_hotoken', action='store_true')
    parser.add_argument('--use_prior', action='store_true')
    parser.add_argument('--use_exp', action='store_true')

    parser.add_argument('--alpha', default=0.5, type=float)
    parser.add_argument('--gamma', default=0.2, type=float)
    parser.add_argument('--hyper_lambda', type=float, default=2.8)

    # adapter
    parser.add_argument('--use_insadapter', action='store_true')
    parser.add_argument('--adapter_num_layers', type=int, default=1)
    parser.add_argument('--adapt_dim', default=32, type=int)
    parser.add_argument('--adapter_alpha', default=1., type=float)
    parser.add_argument('--adapter_pos', type=str, default='all', choices=['all', 'front', 'end', 'random', 'last', '03','47','811'])
    parser.add_argument('--adapter_scalar', default='learnable_scalar', type=str)

    ## prompt learning
    parser.add_argument('--use_prompt', action='store_true')
    parser.add_argument('--N_CTX', type=int, default=24)  # number of context vectors
    parser.add_argument('--CSC', action='store_true')  # class-specific context
    parser.add_argument('--CTX_INIT', type=str, default='')  # initialization words
    parser.add_argument('--CLASS_TOKEN_POSITION', type=str, default='end')  # # 'middle' or 'end' or 'front'

    # miscellaneous
    parser.add_argument('--job_id', default=1985, type=int)
    parser.add_argument('--vis', action='store_true')
    parser.add_argument('--debug', default=False, action='store_true')


    parser.add_argument('--seed', default=66, type=int)
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--port', default='7894', type=str)
    parser.add_argument('--print-interval', default=100, type=int)
    parser.add_argument('--world-size', default=1, type=int)

    # ── ZeroShotHOIDetector / Qwen + LoRA arguments ───────────────────────────
    parser.add_argument('--training_stage', default=1, type=int, choices=[1, 2],
                        help='Two-stage training: 1=train SAP only, 2=fine-tune Qwen LoRA only')
    parser.add_argument('--qwen_model_name', default='Qwen/Qwen2.5-VL-3B-Instruct', type=str,
                        help='HuggingFace model name for Qwen2.5-VL backbone')
    parser.add_argument('--qwen_cache_dir', default=None, type=str,
                        help='Local cache directory for Qwen model weights (None = HF default)')
    parser.add_argument('--lora_r', default=8, type=int, help='LoRA rank')
    parser.add_argument('--lora_alpha', default=16, type=int, help='LoRA alpha scaling')
    parser.add_argument('--lora_dropout', default=0.05, type=float, help='LoRA dropout')
    parser.add_argument('--use_qlora', action='store_true',
                        help='Load Qwen in 4-bit and train LoRA adapters; incompatible with --use_gradient_checkpointing')
    parser.add_argument('--bnb_4bit_quant_type', default='nf4', type=str, choices=['nf4', 'fp4'],
                        help='bitsandbytes 4-bit quantization type used when --use_qlora is set')
    parser.add_argument('--bnb_4bit_compute_dtype', default='bf16', type=str, choices=['fp16', 'bf16', 'fp32'],
                        help='bitsandbytes compute dtype used when --use_qlora is set')
    parser.add_argument('--bnb_4bit_use_double_quant', action='store_true',
                        help='Use nested/double quantization for QLoRA')
    parser.add_argument('--sap_in_channels', default=2048, type=int,
                        help='Input channels of merged visual feature map fed to SAP (Qwen2.5-VL-3B out_hidden_size=2048)')
    parser.add_argument('--sap_embed_dim', default=1280, type=int,
                        help='Internal embedding dimension of SpatialAwarePooling (default keep 1280)')
    parser.add_argument('--sap_num_heads', default=8, type=int,
                        help='Number of attention heads in SAP cross-attention')
    parser.add_argument('--sap_roi_output_size', default=7, type=int,
                        help='ROIAlign output spatial size (H=W) for SAP')
    parser.add_argument('--sap_spatial_scale', default=0.03125, type=float,
                        help='Spatial scale for ROIAlign (1/stride; R50 stride-32 → 1/32≈0.03125)')
    parser.add_argument('--num_candidates', default=117, type=int,
                        help='Number of HOI candidate text prompts (117 for HICO-DET verb classes)')
    parser.add_argument('--interactiveness_loss_weight', default=1.0, type=float,
                        help='Weight for the interactiveness (Eq.7) focal loss term')
    parser.add_argument('--matching_loss_weight', default=1.0, type=float,
                        help='Weight for the candidate matching (Eq.8) focal loss term')
    parser.add_argument('--qwen_dynamic_image', action='store_true',
                        help='Use dynamic-resolution image preprocessing for Qwen (skip CLIP resize branch)')
    parser.add_argument('--stage1_binary_thresh', default=0.5, type=float,
                        help='Binary threshold for stage-1 relation existence evaluation')
    parser.add_argument('--stage1_eval_interval', default=1, type=int,
                        help='Run stage-1 binary evaluation every N epochs (<=0 to disable)')
    parser.add_argument('--stage1_eval_max_batches', default=200, type=int,
                        help='Max number of test batches used for stage-1 binary eval (<=0 means full test set)')
    parser.add_argument('--stage1_disable_amp', action='store_true',
                        help='Disable AMP in stage-1 training for debugging numerical instability (slower)')
    parser.add_argument('--oracle_eval', action='store_true',
                        help='Evaluate with GT human-object pairs instead of DETR proposals (oracle upper bound)')
    parser.add_argument('--stage2_use_gt_pairs', action='store_true',
                        help='In stage-2 training, build human-object pairs from GT targets and skip DETR proposal extraction')
    parser.add_argument('--stage2_shuffle_candidates', action='store_true',
                        help='During stage-2 training, randomly shuffle each pair candidate list before matching')
    parser.add_argument('--stage2_candidate_dropout_prob', default=0.0, type=float,
                        help='During stage-2 training, randomly drop non-GT candidates with this probability')
    parser.add_argument('--stage2_candidate_dropout_min_keep', default=4, type=int,
                        help='Minimum number of candidates to keep per pair after stage-2 candidate dropout')
    parser.add_argument('--stage2_max_gt_pairs_per_batch', default=0, type=int,
                        help='Cap GT pairs per batch during stage-2 only when debugging memory; 0 keeps all GT pairs')
    parser.add_argument('--skip_eval_during_train', action='store_true',
                        help='Skip end-of-epoch evaluation during training and only save checkpoints')
    parser.add_argument('--use_gradient_checkpointing', action='store_true',
                        help='Use gradient checkpointing to reduce memory usage')
    parser.add_argument('--eval_pair_chunk_size', default=4, type=int,
                        help='During evaluation, process at most this many pairs per image chunk to avoid Qwen OOM')
    parser.add_argument('--eval_shared_prefix_cache', action='store_true',
                        help='During evaluation, enable shared-prefix cache for Qwen pair matching')
    parser.add_argument('--debug_train_samples', default=0, type=int,
                        help='If > 0, truncate the training dataset to this many samples for quick debugging')
    parser.add_argument('--debug_test_samples', default=0, type=int,
                        help='If > 0, truncate the test dataset to this many samples for quick debugging')
    parser.add_argument('--debug_max_iters', default=0, type=int,
                        help='If > 0, stop training after this many iterations for quick debugging')
    parser.add_argument('--debug_skip_eval', action='store_true',
                        help='Skip end-of-epoch evaluation during training for faster debugging')
    parser.add_argument('--profile_eval_single_image', action='store_true',
                        help='Print one-image eval timing breakdown for stage-2 inference on rank 0')

    args = parser.parse_args()
    if args.use_qlora and args.use_gradient_checkpointing:
        parser.error('--use_qlora and --use_gradient_checkpointing must not be enabled together')
    return args
