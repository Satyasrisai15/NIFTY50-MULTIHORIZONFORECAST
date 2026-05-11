"""
CLI Script: Download & Clean NIFTY 50 Data
==========================================
Downloads OHLCV data for all 50 NIFTY constituent stocks from Yahoo Finance,
then cleans each stock's data (sort, dedup, causal forward-fill).
Usage:
    python scripts/download_data.py
    python scripts/download_data.py --start 2010-01-01 --end 2024-01-01
"""
import sys
import os
import argparse
import logging
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data.download_data import download_all_stocks
from src.data.clean_data import clean_all_stocks
def main():
    parser = argparse.ArgumentParser(
        description="Download and clean NIFTY 50 stock OHLCV data."
    )
    parser.add_argument(
        "--start",
        type=str,
        default="2005-01-01",
        help="Start date (YYYY-MM-DD). Default: 2005-01-01",
    )
    parser.add_argument(
        "--end",
        type=str,
        default="2025-01-01",
        help="End date (YYYY-MM-DD). Default: 2025-01-01",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/raw",
        help="Output directory for raw CSVs. Default: data/raw",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.5,
        help="Delay between downloads in seconds (rate limiting). Default: 0.5",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip download step, only run cleaning on existing files.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging.",
    )
    args = parser.parse_args()
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    print("=" * 60)
    print("  NIFTY 50 Data Pipeline")
    print("  Step 1: Download → Step 2: Clean")
    print("=" * 60)
    if not args.skip_download:
        print("\n📥 Step 1/2: Downloading OHLCV data from Yahoo Finance...\n")
        download_all_stocks(
            start_date=args.start,
            end_date=args.end,
            output_dir=args.output_dir,
            delay=args.delay,
        )
    else:
        print("\n⏭️  Step 1/2: Skipping download (--skip-download flag set)\n")
    print("\n🧹 Step 2/2: Cleaning downloaded data...\n")
    clean_all_stocks(
        input_dir=args.output_dir,
        output_dir=args.output_dir,
    )
    print("\n🎉 Data pipeline complete!")
    print(f"   Clean CSVs are in: {args.output_dir}/")
    print(f"   Ready for feature engineering (next step).\n")
if __name__ == "__main__":
    main()
