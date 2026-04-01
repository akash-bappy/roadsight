#!/bin/bash

# Clear RAM caches
echo "Clearing RAM caches..."
sync
sudo sh -c "echo 3 > /proc/sys/vm/drop_caches"
echo "RAM caches cleared."

# Clear CUDA memory (assumes PyTorch is installed)
echo "Clearing CUDA memory..."
python3 -c "import torch; torch.cuda.empty_cache()" 2>/dev/null || echo "PyTorch not available or CUDA not present."