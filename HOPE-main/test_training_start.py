import sys
sys.path.append("src")
from train.train_HOPE_ppo_modular import main
import argparse
import unittest
from unittest.mock import patch

if __name__ == "__main__":
    # Test if training starts by running a few episodes
    with patch("argparse.ArgumentParser.parse_args", return_value=argparse.Namespace(
        agent_ckpt=None,
        train_episode=3,
        eval_episode=1,
        verbose=True,
        visualize=False
    )):
        print("Starting training start test...")
        try:
            main()
            print("Training start test SUCCESSful.")
        except Exception as e:
            print(f"Training start test FAILED: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)
