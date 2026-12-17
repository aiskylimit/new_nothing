"""Standalone training entrypoint for the AMiD baseline."""

from common.distillm_trainer import run_baseline_main
from methods.amid.arguments import get_amid_args
from methods.amid.loss import amid_loss


def main():
    args = get_amid_args()
    run_baseline_main(args, distil_loss_fn=amid_loss, method_name="AMID")


if __name__ == "__main__":
    main()
