import os
import glob
import time
import numpy as np

# Tried numba to speed this up... seems faster on my machine?
# Not 100% sure if this is the best way to do it.
from numba import njit, prange


# This script was used for preliminary denoising experiments on CT volumes.
# It is NOT optimized and was mainly intended to sanity-check the idea.
# For production use this probably needs cleanup / refactoring.

@njit(parallel=True)
def dne_alrm_fast1(volume, window_shape, keep_fraction):
    out = volume.copy()
    numwind = (2*window_shape[0]+1)*(2*window_shape[1]+1)*(2*window_shape[2]+1)

    keep_n = int(numwind * keep_fraction)

    # prange here is supposed to parallelize the loop
    for x in range(window_shape[2], volume.shape[2]- window_shape[2]):
        for y in range(window_shape[1], volume.shape[1]-window_shape[1]):
            for z in prange(window_shape[0], volume.shape[0]-window_shape[0]):
                # manually build window since slicing seemed slow in numba
                idx = 0
                window = np.zeros(numwind, dtype=volume.dtype)

                for dz in range(-window_shape[0],window_shape[0]+1):
                    for dy in range(-window_shape[1],window_shape[1]+1):
                        for dx in range(-window_shape[2],window_shape[2]+1):
                            window[idx] = volume[z+dz, y+dy,x+dx]
                            idx+=1

                center_val = volume[z,y,x]
                diffs = np.abs(window-center_val)

                ixs = np.argsort(diffs)

                ix0 = (numwind-keep_n)//2

                acc = 0
                for i in prange(ix0, ix0+keep_n):
                    acc += window[ixs[i]]

                out[z,y,x] = acc/keep_n

    return out


'''
def dne_alrm(volume, radius=2, keep_fraction=0.5):
    out = volume.copy()
    w = (2*radius+1)**3
    keep_n = int(w*keep_fraction)

    for z in range(radius, volume.shape[0] - radius):
        for y in range(radius, volume.shape[1] - radius):
            for x in range(radius, volume.shape[2] - radius):
                window = volume[z-radius:z+radius+1, y-radius:y+radius+1, x-radius:x+radius+1].ravel()
                diffs = np.abs(window-volume[z,y,x])
                ixs = np.argsort(diffs)
                ix0 = (len(ixs) - keep_n) // 2
                out[z, y, x] = window[ixs[ix0:ix0+keep_n]].mean()

    return out
'''

os.system("rm -rf denoised")
os.system("mkdir denoised")

for path in glob.glob(os.path.join("/data2/ct/CPTAC-LUAD/npy", "*.npy")):
    vol = np.load(path)
    print("starting", path, vol.shape)
    t0 = time.time()

    #denoised = dne_alrm_fast(vol,[2,2,2], 0.5)
    denoised = dne_alrm_fast(vol,[1,1,0], 0.5)
    print("done in ", time.time()-t0)
    np.save("denoised/"+ path.split("/")[-1].split(".npy")[0]+"_dneALRM.npy", denoised)

    #mid_slice = denoised[denoised.shape[0] // 2]
    #np.save(out_path.replace(".npy", "_mid.npy"), mid_slice)


