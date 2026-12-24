"""Standalone training entrypoint for the DistiLLM baseline."""

from common.distillm_trainer import run_baseline_main
from methods.distillm.arguments import get_distillm_args
from methods.distillm.loss import distillm_loss


def main():
    args = get_distillm_args()
    run_baseline_main(args, distil_loss_fn=distillm_loss, method_name="DISTILLM")


if __name__ == "__main__":
    main()
