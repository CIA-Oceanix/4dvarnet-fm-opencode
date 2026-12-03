import argparse
import logging

import hydra

from data.normalization import compute_l63_norm_stats, save_norm_stats

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Precompute L63 per-channel z-score stats on the training windows")
    parser.add_argument("--config", default="experiment/L63B_directunet_monaiM")
    parser.add_argument("--output", default="experiments/l63_norm_stats.pt")
    args = parser.parse_args()

    with hydra.initialize(config_path="config", version_base="1.3"):
        cfg = hydra.compose(args.config)
    stats = compute_l63_norm_stats(cfg.data)
    logger.info(f"mean {stats['mean'].tolist()}; std {stats['std'].tolist()}")
    save_norm_stats(args.output, stats)
    logger.info(f"Saved stats to {args.output}")


if __name__ == "__main__":
    main()
