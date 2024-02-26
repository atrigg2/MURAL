
import numpy as np
import matplotlib.pyplot as plt
import glob
from matplotlib.patches import Rectangle


fset = 7

base_fold = 'search_sample_SFR/search_sample_SFR/'

real_data_in = np.load(base_fold+'spatial_BFs_real_SFR.npy')
data = real_data_in[:, 1].astype(float)
# data = np.array([data[7]])

bkgd_files_all = glob.glob(base_fold+'rotated_bkgd_good/*.npy')
bkgd_count = 1000*len(bkgd_files_all)

bursts = []
tot_consider = -1
for bkgd_file in bkgd_files_all:
    burst = bkgd_file.split('_')[-1][:-4]
    if burst not in bursts:
        bursts.append(burst)

bkgd_all = np.zeros(shape=(1000*fset, len(bursts)))

for (bdx, burst) in enumerate(bursts):
    bkgd_files = glob.glob(base_fold+'rotated_bkgd_good/*'+burst+'.npy')
    print(burst, '\t', len(bkgd_files))
    for i in range(fset):
        # print(i)
        bkgd_this = np.load(bkgd_files[i])
        bkgd_all[:, bdx][i*1000:i*1000+1000] = bkgd_this


# end

# bkgd_files = glob.glob(base_fold+'rotated_bkgd_good/*GRB180128215.npy')
# # bkgd_files = glob.glob(base_fold+'rotated_bkgd_good/*GRB180128215.npy')
# # bkgd_all = None

# for i in range(0, len(bkgd_files)):
#     bkgd_file = bkgd_files[i]
#     bkgd_this = np.load(bkgd_file)
#     if len(bkgd_this) > 0:
#         bkgd_all[:,i] = bkgd_this
#         # bkgd_that = bkgd_this#[:,1].astype(float)
#         # if bkgd_all is None:
#         #     bkgd_all = bkgd_that
#         # else:
#         #     bkgd_all = np.concatenate((bkgd_all, bkgd_that))
#         if max(bkgd_this)>100:
#             print(max(bkgd_this), '\t', bkgd_file)
#     else:
#         end


# # Make some fake data
# np.random.seed(42)
# fake_bkgd = np.random.randn(100000)
# fake_data = np.random.randn(50)

bins_set = np.logspace(-2, 3.5, 100)

data_y = (np.arange(0, len(data))+1)[::-1]
data_x = np.sort(data)


bkgd_y = (np.arange(0, len(bkgd_all.flatten()))+1)[::-1]
bkgd_y = bkgd_y * (data_y[0]/bkgd_y[0])
bkgd_x = np.sort(bkgd_all.flatten())

# # Make fake foreground cdf
# count, bins_count = np.histogram(data, bins=bins_set)
# pdf = count #/ sum(count)
# cdf = np.cumsum(np.flip(pdf))
# cdf = np.flip(cdf)

# # Make fake background cdf
# bkgd_count, bkgd_bins_count = np.histogram(bkgd_all, bins=bins_set)
# bkgd_pdf = bkgd_count * sum(count) /  sum(bkgd_count)
# bkgd_cdf = np.cumsum(np.flip(bkgd_pdf))
# bkgd_cdf = np.flip(bkgd_cdf)

# Plot distributions
fig = plt.figure()
ax = fig.add_subplot(111)
plt.grid(which='both', zorder=0)
ax.set_axisbelow(True)
# plt.step(bkgd_bins_count[1:], bkgd_cdf, color='black', label='Background')
plt.step(bkgd_x, bkgd_y, color='black', label='Background GRBs')
# plt.step(bins_count[1:], cdf, color='red', label='Foreground')
if len(data_y) == 1:
    plt.scatter(data_x, data_y, color='red', s=20, label='MGF Candidates')#Foreground')
else:
    plt.step(data_x, data_y, color='red', label='MGF Candidates')#Foreground')
plt.legend()
plt.xscale('log')
plt.xlim(pow(10, -3), pow(10, 3.5))
plt.yscale('log')
plt.ylim(pow(10, -1), pow(10, 1.5))
# plt.show()

# Calculate and plot confidence intervals
# set_draws = 100000
# if set_draws < len(bkgd_all):
# get_confidence_intervals(bkgd_all, data, 1000)


bkgd = bkgd_all
frgd = data
num_draws = 1000000


# def get_confidence_intervals(bkgd, frgd, num_draws):
"""
Parameters:
-----------
bkgd: list/array
    background that you want to sample from
    
frgd: list/array
    sample that you want to create confidence
    intervals for
    
num_draws: int
    number of random draws from the background
    (the larger the number, the more accurate)
    
Returns:
-----------
just plots the confidence intervals on plot
"""
all_ys = []

# I typically set the number of bins to the number
# of foreground samples, but Josh prefers to increase
# this number for smoother intervals
# bins = np.linspace(-4, 4, len(frgd))
# bins = np.logspace(-4, 4, len(frgd))
# bins = np.linspace(0.001, 10000, 1000)
bins = np.logspace(-4, 4, 1000)

int_set = np.arange(0, fset*1000)
dx_set = int_set[0:len(frgd)]

for n in range(num_draws):

    # Randomly draw from background distribution w/o replacement
    # rand_bkgd = np.random.choice(bkgd, size=len(frgd), replace=False)
    rand_bkgd_dxs = np.random.choice(int_set, size=len(frgd))
    mdx = rand_bkgd_dxs + dx_set * fset * 1000
    rand_bkgd = bkgd.flatten()[mdx]

    # Here, I calculated the time offsets for the O3 paper
    # I've removed this but you can perform any calculations
    # on the background that you need here

    # Make inverse cumulative distribution for each draw
    h = np.histogram(rand_bkgd, bins=bins)
    cdf = np.cumsum(np.flip(h[0]))
    # # Normalize cdf
    # cdf = cdf/cdf[-1]
    cdf = cdf * (data_y[0] / len(frgd))
    cdf = np.flip(cdf)
    all_ys.append(cdf)
all_ys = np.array(all_ys)

# Calculate and plot confidence intervals


bdx = np.argmin(abs(bins-max(data)))

# Comb through each bin on the x-axis
# and calculate CIs on the y-axis
for i in range(len(bins)-1):

    # Width of xbin
    width = bins[i+1] - bins[i]
    # All random draws falling within xbin
    val = [frac[i] for frac in all_ys]

    if i == bdx:
        print(sum(val), '\t', sum(val)/len(val))

    # #4 sigma
    lower = np.percentile(val, 0.00315)
    upper = np.percentile(val, 99.99685)
    height = upper-lower
    # plt.scatter(bins[i], lower, color='white')
    ax.add_patch(Rectangle((bins[i], lower), width, height, fc='#B9EDC4'))

    # 3 sigma / 99 %
    lower = np.percentile(val, 0.135)
    upper = np.percentile(val, 99.865)
    height = upper - lower
    # plt.scatter(bins[i], lower, color='white')
    ax.add_patch(Rectangle((bins[i], lower), width, height, fc='#BCECED'))

    # 2 sigma / 95 %
    lower = np.percentile(val, 2.275)
    upper = np.percentile(val, 97.725)
    height = upper - lower
    ax.add_patch(Rectangle((bins[i], lower), width, height, fc='#91CBC1'))

    # 1 sigma / 68 %
    lower = np.percentile(val, 15.865)
    upper = np.percentile(val, 84.135)
    height = upper - lower
    ax.add_patch(Rectangle((bins[i], lower), width, height, fc='#3A8372'))

plt.xlabel('$\Omega$', fontsize=14)
plt.ylabel('Count', fontsize=14)
ax.set_aspect(1./ax.get_data_ratio(), adjustable='box')
plt.yticks(fontsize=12)
plt.xticks(fontsize=12)
plt.tight_layout()
#plt.subplots_adjust(hspace=0.005, wspace=0.001, top=1.0, bottom=0.15)
plt.savefig('grb180128_pop_significance.pdf', dpi=500, bbox_inches='tight')


plt.show()


# plt.show()
# else:
#     print('neeed more background for this number of draws')
