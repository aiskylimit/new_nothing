"""Standalone training entrypoint for the CSD baseline."""

from common.distillm_trainer import run_baseline_main
from methods.csd.arguments import get_csd_args
from methods.csd.loss import csd_loss


def main():
    args = get_csd_args()
    run_baseline_main(args, distil_loss_fn=csd_loss, method_name="CSD")


if __name__ == "__main__":
    main()
