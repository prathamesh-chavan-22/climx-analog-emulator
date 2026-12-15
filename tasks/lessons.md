# Lessons (ClimX)

- **No compute on the laptop.** Heavy jobs go to Kaggle CPU kernels or Colab CPU sessions; the laptop only edits, pushes, downloads results, merges and submits. (User, 14 Dec: "Yes no work on my laptop".)
- **Refresh the Kaggle token myself** (12 h lifetime) with the SDK procedure in the memory note; don't ask the user to log in.
- **Ask running peer sessions / read their memory notes first** when the user says another agent knows how (token refresh, Colab CLI).
- **Kernel logs:** `kaggle kernels logs -f <kernel> > file` inside a reconnect loop; piping through `tail` shows nothing.
- **Kaggle CPU kernel = 4 vCPUs**, about one laptop worker for this job; size shards accordingly. Outputs of a running kernel cannot be downloaded and the CLI has no cancel: plan shards so nothing is redundant.
- **Never pass shell lists read from CRLF files into generated code** (a stray `\r` broke two kernels). Build with literal args and `ast.parse` every generated script before pushing.
- **Don't fancy-index a memmap** (`np.load(mmap_mode="r")[:, sel]`): load the block into RAM first.
- **Close netCDF files** before reopening (segfault otherwise).
- **Kernel script size:** a ~3 MB script is rejected (400 Bad Request); keep bundles small and compute inputs in the kernel.
- **Test cheap first:** run a variant on the lite grid with held-out scenarios before spending full-resolution compute (the aerosol variant was rejected in 25 minutes for 0.09 Colab units).
- **Put a `timeout` on every remote CLI call in a watcher** (a hung `colab exec` left three VMs idle for 2 h), and check WSL load before relying on the WSL colab CLI.
