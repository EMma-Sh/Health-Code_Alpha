# Convenience entrypoint
import subprocess, sys
print('Running training for all datasets. Make sure you placed CSV files in data/ as described in README.')
subprocess.run([sys.executable, 'train.py'], check=True)
