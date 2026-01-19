import sys
sys.path.append("src")
import argparse
import multiprocessing as mp
from train.train_HOPE_ppo import main

if __name__ == "__main__":
    # Test with 2 workers for 1000 steps
    # Patch sys.argv for testing
    import sys
    sys.argv = [
        "train_HOPE_ppo.py",
        "--n_workers", "2",
        "--train_steps", "100",
        "--project_name", "Test_HOPE"
    ]
    
    try:
        main()
        print("Parallel Test SUCCESS")
    except Exception as e:
        print(f"Parallel Test FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
