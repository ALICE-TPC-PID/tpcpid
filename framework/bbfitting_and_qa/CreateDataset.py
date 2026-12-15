import os, sys, json
from datetime import datetime
import numpy as np
import scipy as sc
import matplotlib.pyplot as plt
from matplotlib import cm
import tqdm
import matplotlib.colors as mcolors
import argparse

# import matplotlib as mpl
# import mplhep as hep
# plt.style.use(hep.style.ALICE)
# for key in mpl.rcParams.keys():
#     if key.startswith('legend.'):
#         mpl.rcParams[key] = mpl.rcParamsDefault[key]

parser = argparse.ArgumentParser()
parser.add_argument("-c", "--config", default="configuration.json", help="Path to configuration file")
args = parser.parse_args()

config = args.config
with open(config, 'r') as config_file:
    CONFIG = json.load(config_file)
sys.path.append(CONFIG['settings']['framework'] + "/framework")
from base import *
from utils.classes.v0selection import *
from math_functions import *
from neural_network_class.NeuralNetworkClasses.extract_from_root import *

LOG = logger(min_severity=CONFIG["process"].get("severity", "DEBUG"), task_name="CreateDataset")

LOG.info("--- Starting the data preparation script ---")

period = CONFIG['dataset']['period']
apass = CONFIG['dataset']['pass']
mode = CONFIG['createTrainingDatasetOptions'].get("loading_mode", "full")
samplesize = int(CONFIG['createTrainingDatasetOptions']['samplesize'])
LOG.info(f"Training data samplesize is set to {samplesize}")

output_path = os.path.join(CONFIG['output']['general']['path'],"trees","merged_tree_for_training.root")
CONFIG["output"]["createTrainingDataset"]["training_data"] = output_path

date = datetime.today().strftime('%d%m%Y')
plot_path = os.path.join(CONFIG['output']['general']['path'], "QA", "createTrainingDataset")

dir_tree = CONFIG['output']['shiftNsigma']['Skimmedtree_shiftedNsigma_path']
LOG.info("Period: " + period + "; apass: " + apass + "; input is: " + dir_tree)

momentum_ranges = {
    "Electrons": eval(CONFIG['createTrainingDatasetOptions'].setdefault('cutElectrons', "[0.11,5.]")),
    "Pions": eval(CONFIG['createTrainingDatasetOptions'].setdefault('cutPions', "[0.11,20.]")),
    "Kaons": eval(CONFIG['createTrainingDatasetOptions'].setdefault('cutKaons', "[0.12,2.]")),
    "Protons": eval(CONFIG['createTrainingDatasetOptions'].setdefault('cutProtons', "[0.12,15.]")),
    "Deuteron": eval(CONFIG['createTrainingDatasetOptions'].setdefault('cutDeuteron', "[0.3,2.]")),
    "Triton": eval(CONFIG['createTrainingDatasetOptions'].setdefault('cutTriton', "[0.3,1.]"))
}
sigmaranges = {
    "Electrons": eval(CONFIG['createTrainingDatasetOptions'].setdefault('sigmarangeElectrons', "3")),
    "Pions": eval(CONFIG['createTrainingDatasetOptions'].setdefault('sigmarangePions', "3")),
    "Kaons": eval(CONFIG['createTrainingDatasetOptions'].setdefault('sigmarangeKaons', "3")),
    "Protons": eval(CONFIG['createTrainingDatasetOptions'].setdefault('sigmarangeProtons', "3")),
    "Deuteron": eval(CONFIG['createTrainingDatasetOptions'].setdefault('sigmarangeDeuteron', "3")),
    "Triton": eval(CONFIG['createTrainingDatasetOptions'].setdefault('sigmarangeTriton', "3"))
}
norm_cfg = CONFIG['createTrainingDatasetOptions'].setdefault('normalizations', {})
norm_cfg.setdefault('fHadronicRate', 50)     # or "50" or "lambda x: x/50"
norm_cfg.setdefault('fFt0Occ', 60000)

phi_entrance_config = CONFIG['createTrainingDatasetOptions'].get('phiEntrance', {})
use_phi_entrance = phi_entrance_config.get('activate', False)
phi_entrance_coeff_1 = phi_entrance_config.get('coeff1', 1.026)
phi_entrance_coeff_2 = phi_entrance_config.get('coeff2', 85)

def to_callable(v):
    if callable(v):
        return v
    if isinstance(v, (int, float)):
        return lambda x, a=v: x / a
    if isinstance(v, str):
        v = v.strip()
        if v.startswith("lambda"):
            return eval(v, {"__builtins__": {}})
        return lambda x, a=float(v): x / a
    raise TypeError(f"Unsupported type: {type(v)}")

normalizations = {k: to_callable(v) for k, v in norm_cfg.items()}

particles = particle_info['particles']
masses = particle_info['masses']

write_config(CONFIG, args.config)

LABELS_X = CONFIG['createTrainingDatasetOptions']['labels_x']
LABELS_Y = CONFIG['createTrainingDatasetOptions']['labels_y']
import_labels = [*LABELS_Y, *LABELS_X, 'fPidIndex','fRunNumber']
# Derived inputs of NNv6 / NNv7, which are not branches of the skimmed tree:
#   fPhiGlobal         : copy of the raw fPhi, before fPhi is folded into the TPC sector
#   fNClsTPCPIDOverTPC : computed from fNormNClustersTPCPID (raw count) and fNormNClustersTPC
#   fNClsSharedOverTPC : computed from fNormNClustersShared (raw count) and fNormNClustersTPC
use_phi_global = "fPhiGlobal" in LABELS_X
use_ncl_ratio = "fNClsTPCPIDOverTPC" in LABELS_X
use_shared_ratio = "fNClsSharedOverTPC" in LABELS_X
if use_phi_global and "fPhi" not in LABELS_X:
    raise ValueError("fPhiGlobal is only defined together with fPhi in labels_x")
if (use_ncl_ratio or use_shared_ratio) and "fNormNClustersTPC" not in LABELS_X:
    raise ValueError("fNClsTPCPIDOverTPC and fNClsSharedOverTPC need fNormNClustersTPC in labels_x")
tree_labels = [l for l in import_labels if l != "fPhiGlobal"]
tree_labels = ["fNormNClustersTPCPID" if l == "fNClsTPCPIDOverTPC" else l for l in tree_labels]
tree_labels = ["fNormNClustersShared" if l == "fNClsSharedOverTPC" else l for l in tree_labels]
LOG.debug(f"Data import labels are {import_labels}, read from the tree as {tree_labels}")

## Loading data and models

cload = load_tree()
TTree = cload.trees(dir_tree)
if mode=="full":
    labels, fit_data = cload.load(use_vars=tree_labels, path=dir_tree, load_latest=True, verbose=True)
else:
    v0_labels, v0_data = cload.load(use_vars=tree_labels, path=dir_tree, key="O2V0Tree", load_latest=True, verbose=True)

    ### Armenteros Podolanski selection
    alphaQt_l, alphaQt_d = cload.load(use_vars=["fAlphaV0", "fQtV0"], path=dir_tree, key="O2V0Tree", load_latest=True, verbose=True)
    v0_particle_type = checkV0(alphaQt_d[:,alphaQt_l=="fAlphaV0"].flatten(), alphaQt_d[:,alphaQt_l=="fQtV0"].flatten(), **v0_cut_dict) ### Returns boolean list of shape (4, n)
    mask_accept_V0 = np.sum(v0_particle_type, axis=0).astype(bool)

    fig = plt.figure(figsize=(16, 10))
    plt.hist2d(alphaQt_d[:,alphaQt_l=="fAlphaV0"].flatten(), alphaQt_d[:,alphaQt_l=="fQtV0"].flatten(), bins=(500,500), range = ((-1.05,1.05), (0,0.25)), cmap = plt.cm.jet, norm=mcolors.LogNorm())
    plt.xlabel(r"$\alpha$")
    plt.ylabel(r"$q_T$ (GeV/c)")
    plt.text(0,0.18, horizontalalignment='center', verticalalignment='center', fontsize=30, s=r"K$^{S}_0$", c="white")
    plt.text(-0.7,0.07, horizontalalignment='center', verticalalignment='center', fontsize=35, s=r"$\overline{\Lambda}$", c="white")
    plt.text(0.7,0.07, horizontalalignment='center', verticalalignment='center', fontsize=35, s=r"$\Lambda$", c="white")
    plt.colorbar(aspect=30, pad=0.01)
    plot_cuts(**v0_cut_dict)
    plt.savefig(os.path.join(plot_path, "ArmenterosPodolanski_LHC24ar.pdf"), bbox_inches='tight')

    del alphaQt_d, alphaQt_l

    tpctof_labels, tpctof_data = cload.load(use_vars=tree_labels, path=dir_tree, key="O2tpctofTree", load_latest=True, verbose=True)

    labels = tpctof_labels
    fit_data = v0_data[mask_accept_V0]
    fit_data = np.vstack((fit_data, tpctof_data))
    del tpctof_data

def check_particle_content(lbls, data, messages=None):
    particles_found = dict()
    for i, m in enumerate(tqdm(np.sort(np.unique(data.T[lbls=='fMass']))[:4])):
        mask = (data.T[lbls=='fMass'].flatten() == m)
        particle = particles[np.where(np.abs(np.array(masses) - m)<0.001)[0][0]]
        particles_found[particle] = np.sum(mask)
    particles_found_str = ""
    for particle, count in particles_found.items():
        particles_found_str += f"{particle}: {count}, "
    print_message = messages if messages is not None else "Particles found: "
    LOG.info(print_message + f": {particles_found_str}")

def calculate_delta_phi(phi):
    sector_width = np.pi / 9.0
    phi = phi % (2 * np.pi)
    idx = np.floor(phi / sector_width)
    lower_boundary = idx * sector_width
    return phi - lower_boundary

check_particle_content(labels, fit_data, messages="Particles found at import")

# Normalize fFT0Occ
if "fFt0Occ" in CONFIG['createTrainingDatasetOptions']['labels_x']:
    ft0occ_index = np.where(labels == 'fFt0Occ')[0][0]  # Locate the index of fFT0Occ in labels
    fit_data[:, ft0occ_index] = normalizations["fFt0Occ"](fit_data[:, ft0occ_index])
    LOG.debug("Using FT0 occupancy option in CreateDataset")

# Normalize fHadronicRate
if "fHadronicRate" in CONFIG['createTrainingDatasetOptions']['labels_x']:
    fHadronicRate_index = np.where(labels == 'fHadronicRate')[0][0]  # Locate the index of fHadronicRate in labels
    fit_data[:, fHadronicRate_index] = normalizations["fHadronicRate"](fit_data[:, fHadronicRate_index])
    LOG.debug("Using Hadronic Rate option in CreateDataset")

# fPhiGlobal: raw global phi, copied before fPhi is converted to the within-sector phi below
if use_phi_global:
    phi_raw_index = np.where(labels == 'fPhi')[0][0]
    fit_data = np.hstack((fit_data, fit_data[:, phi_raw_index:phi_raw_index + 1]))
    labels = np.append(np.asarray(labels).astype(str), "fPhiGlobal")
    LOG.info("Using fPhiGlobal = raw global phi, together with fPhi = within-sector phi")

# fNClsTPCPIDOverTPC = sqrt(N_TPC / N_PID): fNormNClustersTPCPID (raw count) normalised as sqrt(152/N_PID),
# divided by fNormNClustersTPC = sqrt(152/N_TPC)
if use_ncl_ratio:
    labels = np.array(["fNClsTPCPIDOverTPC" if l == "fNormNClustersTPCPID" else l for l in labels])
    ratio_index = np.where(labels == 'fNClsTPCPIDOverTPC')[0][0]
    ncl_index = np.where(labels == 'fNormNClustersTPC')[0][0]
    mask_ratio = (fit_data[:, ratio_index] > 0) & (fit_data[:, ncl_index] > 0)
    LOG.info(f"Removing {np.sum(~mask_ratio)} of {len(mask_ratio)} tracks with fNormNClustersTPCPID <= 0 or fNormNClustersTPC <= 0")
    fit_data = fit_data[mask_ratio]
    fit_data[:, ratio_index] = np.sqrt(152. / fit_data[:, ratio_index]) / fit_data[:, ncl_index]
    LOG.info("Using fNClsTPCPIDOverTPC = sqrt(152/N_PID) / fNormNClustersTPC as input")

# fNClsSharedOverTPC = N_shared / N_TPC, with N_TPC = 152 / fNormNClustersTPC^2, clipped to [0, 1]
if use_shared_ratio:
    labels = np.array(["fNClsSharedOverTPC" if l == "fNormNClustersShared" else l for l in labels])
    shared_index = np.where(labels == 'fNClsSharedOverTPC')[0][0]
    ncl_index = np.where(labels == 'fNormNClustersTPC')[0][0]
    mask_shared = (fit_data[:, shared_index] >= 0) & (fit_data[:, ncl_index] > 0)
    LOG.info(f"Removing {np.sum(~mask_shared)} of {len(mask_shared)} tracks with fNormNClustersShared < 0 or fNormNClustersTPC <= 0")
    fit_data = fit_data[mask_shared]
    shared_frac = fit_data[:, shared_index] * fit_data[:, ncl_index]**2 / 152.
    LOG.info(f"fNClsSharedOverTPC > 1 (clipped to 1) for {np.sum(shared_frac > 1)} of {len(shared_frac)} tracks")
    fit_data[:, shared_index] = np.clip(shared_frac, 0., 1.)
    LOG.info("Using fNClsSharedOverTPC = N_shared / N_TPC as input")

if "fPhi" in CONFIG['createTrainingDatasetOptions']['labels_x']:
    LOG.info("Using phi option in CreateDataset and calculate the delta phi angle (within a given ALICE sector)")
    fPhi_index = np.where(labels == 'fPhi')[0][0]  # Locate the index of fPhi in labels
    fSigned1Pt_index = np.where(labels == 'fSigned1Pt')[0][0]  # Locate the index of fSigned1Pt in labels
    if use_phi_entrance:
        LOG.info("Recalculating Phi at the TPC entrance")
        fit_data[:, fPhi_index] += (phi_entrance_coeff_1 * light_speed_dm_ps * 0.5 * phi_entrance_coeff_2 * fit_data[:, fSigned1Pt_index])
    else:
        LOG.info("No recalculating Phi at the TPC entrance")
    fit_data[:, fPhi_index] = calculate_delta_phi(fit_data[:, fPhi_index])

# if len(fit_data) >= samplesize:
#     ### Downsampling to defined sample size
#     keep = samplesize/len(fit_data)
#     mask_downsample = np.random.uniform(low=0.0, high=1.0, size=len(fit_data)) < keep
#     fit_data = fit_data[mask_downsample]

fig = plt.figure(figsize=(16,9))
x_space = np.logspace(-1., 1., 20*8)
plt.hist2d(fit_data[:,labels=="fTPCInnerParam"].flatten(), fit_data[:,labels=="fTPCSignal"].flatten(), bins=(x_space, np.arange(1,200,0.1)), range=[[-1.,2.],[1.,200.]], cmap=cm.jet, norm=mcolors.LogNorm())
plt.xscale("log")
plt.xlabel("p [GeV/c]")
plt.ylabel("TPC dE/dx [a.u.]")
plt.grid()
plt.savefig(os.path.join(plot_path, "initial_dEdx_vs_p.pdf"))
LOG.debug("Saved initial dE/dx vs. p plot.")

### Trending of MIP vs. runnumber

LOG.info("Processing trending of MIP pions vs. runnumber...")

pions_at_mip = ((np.abs(fit_data[:, labels=="fTPCInnerParam"] - 0.4) < 0.01) * (np.abs(fit_data[:, labels=="fMass"] - 0.13957) < 0.0001)).flatten()
run_numbers = np.sort(np.unique(fit_data[:, labels=="fRunNumber"]))
gaussian_fits = list()
for run in run_numbers:
    # LOG.info("Run: " + str(int(run)))
    run_mask = (fit_data[:, labels=="fRunNumber"] == run).flatten() * pions_at_mip
    run_data = fit_data[run_mask]
    for mult in tqdm(np.arange(0., 3., 0.1)):
        mask = (np.abs(run_data[:, labels=="fNormMultTPC"] - mult) < 0.1).flatten()
        sliced_data = run_data[mask]
        if np.sum(mask) < 1000:
            continue
        hist = np.histogram(sliced_data[:,labels=="fTPCSignal"].flatten(), bins=100, density=True)
        bin_center = (hist[1][1:] + hist[1][:-1]) / 2
        p0 = [1./(np.sqrt(2*np.pi)*0.07*np.average(bin_center, weights=hist[0])),np.average(bin_center, weights=hist[0]),0.07*np.average(bin_center, weights=hist[0])]
        coeff, var_matrix = sc.optimize.curve_fit(gauss_unpacked, bin_center, hist[0], p0=p0)
        gaussian_fits.append([run, mult, *coeff[1:], np.sum(mask)])
gaussian_fits = np.array(gaussian_fits)

if len(gaussian_fits):
    # Use only runs that actually have fits
    unique_runs = np.sort(np.unique(gaussian_fits[:, 0]))
    mapper = {run: i for i, run in enumerate(unique_runs)}

    index_x = [mapper[run] for run in gaussian_fits[:, 0]]

    fig, axs = plt.subplots(3, 1, sharex=True, figsize=(15, 15), gridspec_kw={'hspace': 0})

    scatter0 = axs[0].scatter(index_x, gaussian_fits[:, 2], c=gaussian_fits[:, 1], cmap="jet")
    cbar0 = fig.colorbar(scatter0, ax=axs[0])
    cbar0.set_label("norm. multiplicity", fontsize=18)
    cbar0.ax.tick_params(labelsize=15)
    axs[0].set_xlabel("runnumber", fontsize=18)
    axs[0].grid()

    scatter1 = axs[1].scatter(index_x, gaussian_fits[:, 2], c=gaussian_fits[:, 3], cmap="hot")
    cbar1 = fig.colorbar(scatter1, ax=axs[1])
    cbar1.set_label("gaussian sigma", fontsize=18)
    cbar1.ax.tick_params(labelsize=15)
    axs[1].set_xlabel("runnumber", fontsize=18)
    axs[1].set_ylabel("dE/dx gaussian fit of MIP pions", fontsize=18)
    axs[1].grid()

    axs[2].set_xticks(np.arange(0, len(unique_runs), 1))
    axs[2].set_xticklabels(unique_runs.astype(int), rotation=90, fontsize=15)
    scatter2 = axs[2].scatter(index_x, gaussian_fits[:, 2], c=gaussian_fits[:, -1], cmap="inferno", norm=mcolors.LogNorm())
    cbar2 = fig.colorbar(scatter2, ax=axs[2])
    cbar2.set_label("#points in fit", fontsize=18)
    cbar2.ax.tick_params(labelsize=15)
    axs[2].set_xlabel("runnumber", fontsize=18)
    axs[2].grid()

    plt.savefig(os.path.join(plot_path, "mip_pi_trending.pdf"))

else:
    LOG.info("No data for MIP trending. Skipping...")


### Index reordering

reorder_index = []
for lab in import_labels:
    reorder_index.append(np.where(labels==lab)[0][0])
reorder_index = np.array(reorder_index)
fit_data = fit_data[:,reorder_index]
labels = labels[reorder_index]


### Training data selection ###

# Initial Nsigma selection
new_data = fit_data
full_mask = np.zeros(len(new_data))
for i, m in enumerate(np.sort(np.unique(new_data.T[labels=='fMass']))):
    mask = (new_data.T[labels=='fMass'].flatten() == m)
    particle_name = particles[np.where(np.abs(np.array(masses) - m)<0.001)[0][0]]
    sigma_threshold = sigmaranges[particle_name]
    ratio_data = (new_data.T[labels=='fTPCSignal'].flatten()[mask]*new_data.T[labels=='fInvDeDxExpTPC'].flatten()[mask] - 1.)/0.07
    full_mask[mask] = np.abs(ratio_data)<sigma_threshold
new_data = new_data[full_mask.astype(bool)]
check_particle_content(labels, new_data, messages=f"Particles found after initial {sigma_threshold}-sigma cut")

LOG.info("Selecting data...")

def selector(X, Y, rangeX, rangeY, bins_sigma_mean = 200, p0 = [1.,0,0.1], use_gauss=False):

    X = np.log10(X)
    rangeX = np.log10(rangeX)

    binned_mean = sc.stats.binned_statistic(X, Y, statistic='mean', bins=bins_sigma_mean, range=(rangeX[0],rangeX[1]))
    binned_sigma = sc.stats.binned_statistic(X, Y, statistic='std', bins=bins_sigma_mean, range=(rangeX[0],rangeX[1]))

    bins = np.logspace(rangeX[0], rangeX[1], bins_sigma_mean+1)

    if use_gauss:
        for j in range(bins_sigma_mean):
            try:
                hist1d = np.histogram(Y[(10**X>bins[j]) * (10**X<bins[j+1])], bins_sigma_mean, range=rangeY, density=False)
                if isinstance(p0, str):
                    p0 = [1./(np.sqrt(2*np.pi)*binned_sigma[0][j]),binned_mean[0][j],binned_sigma[0][j]]
                bin_centers = (hist1d[1][:-1] + hist1d[1][1:])/2
                coeff, var_matrix = sc.optimize.curve_fit(gauss_unpacked, bin_centers, hist1d[0]/np.sum(hist1d[0]), p0=p0, bounds = ((-np.inf,-1.,0.),(np.inf,1.,np.inf)))
                if((coeff[1] < 0.5) * (coeff[2] > -0.5) * (coeff[2] < 1.5) * (coeff[2] > 0.7)):
                    binned_mean[0][j], binned_sigma[0][j] = coeff[1], coeff[2]
            except Exception as e:
                LOG.info(e)
                continue

    x_ax = np.linspace(rangeX[0],rangeX[1], bins_sigma_mean)
    mask_poly = (x_ax>rangeX[0]) * (x_ax<rangeX[1])

    try:
        poly_mean = np.polyfit(x_ax[mask_poly],np.array(binned_mean[0])[mask_poly],deg=13)
        poly_sigma = np.polyfit(x_ax[mask_poly],(np.array(binned_mean[0])+np.array(binned_sigma[0]))[mask_poly],deg=13)
        if poly_mean is None or poly_sigma is None:
            LOG.warning("Polyfit failed!")
            return np.ones(len(X)).astype(bool), poly_mean, poly_sigma, binned_mean, binned_sigma
        else:
            particle_name = particles[np.where(np.abs(np.array(masses) - m)<0.001)[0][0]]
            sigma_threshold = sigmaranges[particle_name]
            mask = (np.abs((Y - np.polyval(poly_mean,X))/(np.polyval(poly_sigma,X) - np.polyval(poly_mean, X))) < sigma_threshold)
            if np.sum(mask) <= 100:
                LOG.warning("Polyfit failed, less than 100 points selected!")
                mask = np.ones(len(X)).astype(bool)
            return mask, poly_mean, poly_sigma, binned_mean, binned_sigma
    except Exception as e:
        LOG.info(e)
        return np.ones(len(X)).astype(bool), poly_mean, poly_sigma, binned_mean, binned_sigma


momentum_ranges_array = np.array(list(momentum_ranges.values()))
log_momentum_ranges_array = np.log10(momentum_ranges_array)
rangeY = [-1.,1.]
bins_sigma_mean = 200
x_space = np.logspace(-1., 1.5, 20*8)
y_space = np.linspace(-5, 5, 20*8)

collect_data = 0
for i, m in enumerate(tqdm(np.sort(np.unique(new_data.T[labels=='fMass']))[:4])):

    mask = (new_data.T[labels=='fMass'].flatten() == m)
    particle = particles[np.where(np.abs(np.array(masses) - m)<0.001)[0][0]]

    X = new_data[:,labels=="fTPCInnerParam"].flatten()[mask]
    Y = (new_data[:,labels=='fTPCSignal'].flatten()[mask]*new_data[:,labels=='fInvDeDxExpTPC'].flatten()[mask] - 1.)/0.07

    new_mask, poly_mean, poly_sigma, binned_mean, binned_sigma = selector(X, Y, momentum_ranges_array[i], rangeY, bins_sigma_mean, p0 = "meansigma")

    test_data = new_data[mask]

    if i == 0:
        collect_data = test_data[new_mask * (test_data[:,labels=='fTPCInnerParam'].flatten() > momentum_ranges_array[i][0]) * (test_data[:,labels=='fTPCInnerParam'].flatten() < momentum_ranges_array[i][1])]# + ((test_data[:,labels=='fTPCInnerParam'].flatten() >0.93) * (test_ratio > -1.2) * (test_ratio < 2.7))]
    elif i == 1:
        collect_data = np.vstack((collect_data, test_data[new_mask * (test_data[:,labels=='fTPCInnerParam'].flatten() > momentum_ranges_array[i][0]) * (test_data[:,labels=='fTPCInnerParam'].flatten() < momentum_ranges_array[i][1])]))
    elif i == 2:
        # test_data = new_data[new_data.T[labels=='fMass'].flatten() == m]
        # test_ratio = (test_data[:,labels=='fTPCSignal'].flatten()*test_data[:,labels=='fInvDeDxExpTPC'].flatten() - 1)/0.05
        collect_data = np.vstack((collect_data, test_data[new_mask * (test_data[:,labels=='fTPCInnerParam'].flatten() > momentum_ranges_array[i][0]) * (test_data[:,labels=='fTPCInnerParam'].flatten() < momentum_ranges_array[i][1])]))
    elif i == 3:
        collect_data = np.vstack((collect_data, test_data[new_mask * (test_data[:,labels=='fTPCInnerParam'].flatten() > momentum_ranges_array[i][0]) * (test_data[:,labels=='fTPCInnerParam'].flatten() < momentum_ranges_array[i][1])]))
    elif i == 4:
        collect_data = np.vstack((collect_data, test_data[new_mask * (test_data[:,labels=='fTPCInnerParam'].flatten() > momentum_ranges_array[i][0]) * (test_data[:,labels=='fTPCInnerParam'].flatten() < momentum_ranges_array[i][1])]))
    elif i == 5:
        collect_data = np.vstack((collect_data, test_data[new_mask * (test_data[:,labels=='fTPCInnerParam'].flatten() > momentum_ranges_array[i][0]) * (test_data[:,labels=='fTPCInnerParam'].flatten() < momentum_ranges_array[i][1])]))
    else:
        LOG.info("This mass (" + str(m) + ") is not supported!")

    fig = plt.figure(figsize=(16,9))
    plt.hist2d(X, Y, bins = (x_space, y_space), cmap=cm.jet, norm=mcolors.LogNorm())
    plt.colorbar()
    plt.errorbar(np.logspace(log_momentum_ranges_array[i][0],log_momentum_ranges_array[i][1], bins_sigma_mean), binned_mean[0], yerr=binned_sigma[0], xerr=0, fmt='.', capsize=2., c='black', ls='none', elinewidth=1.)
    plt.plot(10**np.linspace(log_momentum_ranges_array[i][0],log_momentum_ranges_array[i][1], 1000),np.polyval(poly_mean,np.linspace(log_momentum_ranges_array[i][0],log_momentum_ranges_array[i][1], 1000)), linewidth=3., label='Poly. fit (deg = 13), mean')
    plt.plot(10**np.linspace(log_momentum_ranges_array[i][0],log_momentum_ranges_array[i][1], 1000),np.polyval(poly_sigma,np.linspace(log_momentum_ranges_array[i][0],log_momentum_ranges_array[i][1], 1000)), linewidth=3.,  label='Poly. fit (deg = 13), sigma')
    plt.plot(10**np.linspace(log_momentum_ranges_array[i][0],log_momentum_ranges_array[i][1], 1000),
            3*(np.polyval(poly_sigma,np.linspace(log_momentum_ranges_array[i][0],log_momentum_ranges_array[i][1], 1000))-np.polyval(poly_mean,np.linspace(log_momentum_ranges_array[i][0],log_momentum_ranges_array[i][1], 1000))) + np.polyval(poly_mean,np.linspace(log_momentum_ranges_array[i][0],log_momentum_ranges_array[i][1], 1000)),
            c="black", linewidth=3.,  label='Poly. fit (deg = 13), 3 sigma')
    plt.plot(10**np.linspace(log_momentum_ranges_array[i][0],log_momentum_ranges_array[i][1], 1000),
            -3*(np.polyval(poly_sigma,np.linspace(log_momentum_ranges_array[i][0],log_momentum_ranges_array[i][1], 1000))-np.polyval(poly_mean,np.linspace(log_momentum_ranges_array[i][0],log_momentum_ranges_array[i][1], 1000))) + np.polyval(poly_mean,np.linspace(log_momentum_ranges_array[i][0],log_momentum_ranges_array[i][1], 1000)),
            c="black", linewidth=3.,  label='Poly. fit (deg = 13), -3 sigma')

    plt.axvline(momentum_ranges_array[i][0], c='black')
    plt.axvline(momentum_ranges_array[i][1], c='black')

    plt.xscale('log')
    plt.xlabel('p [GeV/c]')
    plt.ylabel('TPC Nσ, σ=7%')
    plt.savefig(os.path.join(plot_path, "dEdx_vs_p_selection_{0}.pdf".format(particle)))
    LOG.debug("Saved dE/dx vs. p selection plot for {0}.".format(particle))

new_data = collect_data

### Down- / Oversampling

LOG.info("Data-points before down-/oversampling: " + str(np.shape(new_data)[0]))

percentages = []
for i, m in enumerate(np.sort(np.unique(new_data.T[labels=='fMass']))):
    percentages.append(np.sum(new_data.T[labels=='fMass'].flatten() == m)*100/np.shape(new_data)[0])

desired_size = samplesize if samplesize>0 else np.shape(new_data)[0]
num_particles = np.shape(np.unique(fit_data.T[labels=='fMass']))[0]

if len(np.unique(new_data.T[labels=='fMass']))==5:
    percentiles = [0.21,0.21,0.21,0.21,0.16]
elif len(np.unique(new_data.T[labels=='fMass']))==4:
    percentiles = [0.25, 0.25, 0.25, 0.25]
else:
    percentiles = [0.18,0.18,0.18,0.18,0.14,0.14]

for i, m in enumerate(np.sort(np.unique(new_data.T[labels=='fMass']))):
    # if i==2:
    #     mask = (new_data.T[labels=='fMass'].flatten() == m)
    #     new_data = np.vstack((new_data,new_data[mask]))
    # if i==1:
    #     mask = (new_data.T[labels=='fMass'].flatten() == m)
    #     keep_others = (~mask).copy()
    #     mask = mask * (np.random.random(np.shape(mask))>0.2)
    #     new_data = new_data[keep_others+mask]

    mask = (new_data.T[labels=='fMass'].flatten() == m)

    ### Downsample
    if np.sum(mask)>desired_size*percentiles[i]:
        keep_others = (~mask).copy()
        mask = mask * (np.random.random(np.shape(mask)[0])<((desired_size*percentiles[i])/np.sum(mask)))
        new_data = new_data[keep_others+mask]
    ### Upsample
    else:
        randint = np.random.randint(0, np.sum(mask)-1, int(np.floor(desired_size*percentiles[i]-np.sum(mask))))
        new_data = np.vstack((new_data, new_data[mask][randint]))


LOG.info("Data-points after down-/oversampling: " + str(np.shape(new_data)[0]))

for i, m in enumerate(np.sort(np.unique(new_data.T[labels=='fMass']))):
    LOG.info(particles[np.where(np.abs(np.array(masses) - m)<0.001)[0][0]] + ": " + str(np.sum(new_data.T[labels=='fMass'].flatten() == m)*100/np.shape(new_data)[0]) + "%")

### Export data to file
cload = load_tree()
cload.export_to_tree(output_path, np.array(labels).astype(str), new_data, overwrite=True)

LOG.info("Exported data to: " + output_path)
