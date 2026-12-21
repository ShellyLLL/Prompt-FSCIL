import argparse
import os

from utils import pprint, set_gpu, set_seed
from models.base.continual_vsmr_trainer import ContinualVSMRFSCILTrainer


DATA_DIR = os.environ.get("FSCIL_DATA_ROOT", "/data/lx/fscil/data")


def get_command_line_parser():
    parser = argparse.ArgumentParser(
        description="Continual VSMR-Prompt FSCIL with a frozen ImageNet-21K ViT-B/16."
    )
    parser.add_argument(
        "--method",
        type=str,
        default="continual_vsmr",
        choices=["continual_vsmr"],
        help="The supported FSCIL architecture on this branch.",
    )
    parser.add_argument(
        "-dataset",
        type=str,
        default="cub200",
        choices=["mini_imagenet", "cub200", "cifar100", "FGVCAircraft", "iNF200"],
    )
    parser.add_argument("-dataroot", type=str, default=DATA_DIR)
    parser.add_argument(
        "--index_list_root",
        type=str,
        default=os.environ.get("FSCIL_INDEX_LIST_ROOT"),
        help="Session split root. Defaults to <dataroot>/index_list.",
    )
    parser.add_argument("-out", type=str, default="ContinualVSMR")

    # Base-session optimization and shared visual Prompt mapping.
    parser.add_argument("-epochs_base", type=int, default=50)
    parser.add_argument("-epochs_new", type=int, default=20)
    parser.add_argument("--vsmr_prompt_temperature", type=float, default=1.0)
    parser.add_argument("--vsmr_lr", type=float, default=2e-4)
    parser.add_argument("--vsmr_weight_decay", type=float, default=1e-4)
    parser.add_argument("--vsmr_logit_scale", type=float, default=16.0)

    # Configurable class memory; one capacity across all stages.
    parser.add_argument("--continual_num_tokens", type=int, default=2)
    parser.add_argument("--continual_kmeans_iterations", type=int, default=10)
    parser.add_argument("--continual_prompt_lr", type=float, default=1e-4)
    parser.add_argument("--continual_prompt_weight_decay", type=float, default=1e-4)
    parser.add_argument("--continual_history_position_weight", type=float, default=0.1)
    parser.add_argument("--continual_history_relation_weight", type=float, default=0.1)
    parser.add_argument("--continual_global_init", type=float, default=0.5)
    parser.add_argument("--continual_feature_batch_size", type=int, default=128)
    parser.add_argument("--continual_eval_batch_size", type=int, default=128)

    # Optional Base-only BCMPC training and one-time novel-prototype calibration.
    parser.add_argument(
        "--continual_calibration",
        action="store_true",
        help="Fit BCMPC on class-disjoint Base episodes and calibrate each novel class once.",
    )
    parser.add_argument("--continual_calibration_reference_shots", type=int, default=10)
    parser.add_argument("--continual_calibration_query_shots", type=int, default=15)
    parser.add_argument("--continual_calibration_way", type=int, default=None,
                        help="Defaults to the real incremental way after dataset setup.")
    parser.add_argument("--continual_calibration_old_way", type=int, default=5)
    parser.add_argument("--continual_calibration_episodes", type=int, default=200)
    parser.add_argument("--continual_calibration_validation_episodes", type=int, default=10)
    parser.add_argument("--continual_calibration_validate_every", type=int, default=20)
    parser.add_argument("--continual_calibration_validation_fraction", type=float, default=0.2)
    parser.add_argument("--continual_calibration_lr", type=float, default=1e-3)
    parser.add_argument("--continual_calibration_mean_weight", type=float, default=1.0)
    parser.add_argument("--continual_calibration_variance_weight", type=float, default=0.1)
    parser.add_argument("--continual_calibration_query_weight", type=float, default=1.0)
    parser.add_argument("--continual_calibration_prior_weight", type=float, default=1e-3)
    parser.add_argument(
        "--continual_calibration_prior",
        choices=["identity", "eb", "none"],
        default="eb",
    )
    parser.add_argument("--continual_calibration_variance_mode", choices=["additive", "clamp"], default="additive")
    parser.add_argument("--continual_calibration_variance_eps", type=float, default=1e-5)
    parser.add_argument("--continual_calibration_log_scale_limit", type=float, default=1.5)

    # Experimental controls; defaults preserve the original Full-model path.
    parser.add_argument("--continual_score_mode", choices=["fused", "global", "context"],
                        default="fused", help="Select the classification scores in every stage.")
    parser.add_argument("--continual_freeze_prompt", action="store_true",
                        help="Keep the Base-trained Prompt fixed during all real increments.")
    parser.add_argument("--continual_skip_checkpoint", action="store_true",
                        help="Write metrics and logs but do not save any model checkpoints.")

    parser.add_argument("--continual_require_cuda", action="store_true",
                        help="Fail rather than silently train on CPU if the selected GPU is unavailable.")

    # Reproducibility and runtime.
    parser.add_argument("-gpu", type=str, default="0")
    parser.add_argument("-num_workers", type=int, default=4)
    parser.add_argument("-seed", type=int, default=1)
    return parser


if __name__ == "__main__":
    parser = get_command_line_parser()
    args = parser.parse_args()
    set_seed(args.seed)
    pprint(vars(args))
    set_gpu(args)
    ContinualVSMRFSCILTrainer(args).train()
