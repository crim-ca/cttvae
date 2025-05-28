import os
import pandas as pd
import logging


_log = logging.getLogger(__name__)


def save_synthetic_data(synthetic_data, output_dir, file_name):
    out_file = os.path.join(output_dir, file_name)
    synthetic_data.to_csv(out_file, index=False)
    _log.info(f"Synthetic data saved to {out_file}")