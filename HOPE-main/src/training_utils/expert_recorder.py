import threading
import queue
import os
import uuid
import time
import numpy as np
import logging

class ExpertRecorder:
    def __init__(self, output_dir):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.queue = queue.Queue()
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()
        self.logger = logging.getLogger("ExpertRecorder")

    def _worker(self):
        while True:
            data = self.queue.get()
            if data is None:
                break
            
            try:
                # filename format: {timestamp}_{uuid}.npz
                timestamp = int(time.time())
                unique_id = uuid.uuid4().hex[:8]
                filename = f"{timestamp}_{unique_id}.npz"
                filepath = os.path.join(self.output_dir, filename)
                
                # data is expected to be a dict
                np.savez_compressed(filepath, **data)
            except Exception as e:
                self.logger.error(f"Failed to save expert data: {e}")
            finally:
                self.queue.task_done()

    def record(self, initial_state, actions, metadata=None):
        """
        initial_state: array describing the vehicle start [x, y, yaw] or full env state
        actions: list of [steer, speed] or similar control commands
        metadata: additional info (scene_type, case_id, etc.)
        """
        save_data = {
            "initial_state": np.array(initial_state),
            "actions": np.array(actions),
        }
        if metadata:
            for k, v in metadata.items():
                save_data[f"meta_{k}"] = v
        
        self.queue.put(save_data)

    def stop(self):
        self.queue.put(None)
        self.thread.join()
