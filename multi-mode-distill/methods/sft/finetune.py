"""Standalone training entrypoint for the SFT baseline."""

from common.distillm_trainer import run_baseline_main
from methods.sft.arguments import get_sft_args


def main():
    args = get_sft_args()
    run_baseline_main(args, distil_loss_fn=None, method_name="SFT")


if __name__ == "__main__":
    main()
