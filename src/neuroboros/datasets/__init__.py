"""
================================================
Neuroboros datasets (:mod:`neuroboros.datasets`)
================================================

.. currentmodule:: neuroboros.datasets

.. autosummary::
    :toctree:

    Forrest - The StudyForrest 3 T dataset.


"""

import os
import re
from functools import partial
from glob import glob

import numpy as np
from scipy.stats import zscore

from ..io import DatasetManager
from ..utils import load as _load_file
from ..spaces import get_mask
from ..searchlights import return_aseg_labels
SURFACE_SPACES = ["fsavg-ico32", "onavg-ico32", "onavg-ico48", "onavg-ico64"]
SURFACE_RESAMPLES = [
    "1step_pial_overlap",
    "1step_pial_area",
    "2step_normals-equal_nnfr",
    "2step_normals-sine_nnfr",
    "msmsulc_uncleaned",
    "msmsulc_uncleaned",
]
VOLUME_SPACES = ["mni-2mm", "mni-3mm", "mni-4mm"]
VOLUME_RESAMPLES = [
    "1step_linear_overlap",
    "1step_fmriprep_overlap",
    "1step_linear_nilearn",
    "1step_linear_overlap_blockavg"
]


def guess_surface_volume(space, resample, lr):
    if space in SURFACE_SPACES or resample in SURFACE_RESAMPLES:
        return "surface"
    if space in VOLUME_SPACES or resample in VOLUME_RESAMPLES:
        return "volume"
    if lr in ["l", "r", "l-cerebrum", "r-cerebrum", "lr"]:
        return "surface"
    return "volume"


def basic_prep(dm, confounds, cortical_mask, z=True, mask=True):
    if mask and cortical_mask is not None:
        dm = dm[:, cortical_mask]
    if z:
        dm = np.nan_to_num(zscore(dm, axis=0))
    return dm


def default_prep(dm, confounds, cortical_mask, z=True, mask=True, gsr=False):
    if mask and cortical_mask is not None:
        dm = dm[:, cortical_mask]
    conf = confounds[0]
    if gsr:
        gs = np.array(confounds[1]["global_signal"])
        conf = np.concatenate([conf, gs[:, np.newaxis]], axis=1)
    finite_mask = np.all(np.isfinite(dm), axis=0)
    beta = np.linalg.lstsq(conf, dm[:, finite_mask], rcond=None)[0]
    dm[:, finite_mask] = dm[:, finite_mask] - conf @ beta
    if z:
        dm = np.nan_to_num(zscore(dm, axis=0))
    return dm


def scrub_prep(dm, confounds, cortical_mask, z=True, mask=True, gsr=False):
    if mask and cortical_mask is not None:
        dm = dm[:, cortical_mask]
    conf, _, keep = confounds
    if gsr:
        gs = np.array(confounds[1]["global_signal"])
        conf = np.concatenate([conf, gs[:, np.newaxis]], axis=1)
    dm = dm[keep]
    finite_mask = np.all(np.isfinite(dm), axis=0)
    beta = np.linalg.lstsq(conf[keep], dm[:, finite_mask], rcond=None)[0]
    dm[:, finite_mask] = dm[:, finite_mask] - conf[keep] @ beta
    if z:
        dm = np.nan_to_num(zscore(dm, axis=0))
    return dm, keep


def make_tmask(
    conf,
    fd_threshold,
    std_dvars_threshold,
    non_steady_state_outlier: bool,
    min_contiguous,
    n_initial=0,
):
    """Frame mask for censoring. Returns (mask, descriptions); mask is True = KEEP.

    n_initial : int, default 0
        Censor the first n_initial frames unconditionally, regardless of the confound
        table. Use instead of non_steady_state_outlier=True when the leading transient
        must be removed for EVERY subject: fMRIPrep's detector is statistical, not
        physical -- nipype's is_outlier() thresholds a modified z-score against the run's
        own MAD, so a noisier run raises its own threshold and the transient slips under
        it, and it stops at the first non-outlier rather than scanning the leading frames.
        Measured on HBN movieDM (N=721): 26% of subjects are not flagged at TR0 yet still
        sit 4.0 SD above their own TR10+ baseline, and those subjects have higher meanFD
        (0.258 vs 0.210, p=0.002) -- so what survives censoring is correlated with motion.
        n_initial=0 leaves behaviour unchanged.

    Restructured so each criterion is applied independently. Previously every criterion
    lived inside "if fd_threshold is not None or std_dvars_threshold is not None", so
    passing None for both returned an all-False mask (nothing retained) and then raised
    NameError on the undefined mask_descriptions. For any config that sets a threshold the
    mask is bit-identical to before.
    """
    if non_steady_state_outlier:
        non_steady_state_outlier = conf["non_steady_state_outlier"]
    else:
        non_steady_state_outlier = np.full_like(
            conf["non_steady_state_outlier"], fill_value=False
        )
    mask = np.zeros((conf.shape[0],), dtype=bool)  # True = outlier, inverted below
    if fd_threshold is not None:
        mask = np.logical_or(mask, conf["framewise_displacement"] > fd_threshold)
    if std_dvars_threshold is not None:
        mask = np.logical_or(mask, conf["std_dvars"] > std_dvars_threshold)
    mask = np.logical_or(mask, non_steady_state_outlier)
    if n_initial:
        mask[:n_initial] = True
    mask = np.logical_not(mask)  # True = Keep, False = Outlier
    if min_contiguous:
        result = mask.copy()
        n = len(mask)
        i = 0
        while i < n:
            if mask[i]:  # Found a True value
                j = i
                while j < n and mask[j]:
                    j += 1
                if (j - i) < min_contiguous:
                    result[i:j] = False
                i = j  # Skip to the end of this segment
            else:
                i += 1
        mask = result
    mask_descriptions = {
        "fd_threshold": fd_threshold,
        "std_dvars_threshold": std_dvars_threshold,
        "non_steady_state_counter": np.sum(non_steady_state_outlier),
        "contiguous_frames": min_contiguous,
        "n_initial": n_initial,
    }
    return mask, mask_descriptions


def advanced_scrub_prep(
    dm, confounds, cortical_mask, z=True, mask=True, gsr=False, **kwargs
):
    if mask and cortical_mask is not None:
        dm = dm[:, cortical_mask]
    conf = confounds[0]
    conf_table = confounds[1]
    keep, _ = make_tmask(conf_table, **kwargs)
    if gsr:
        gs = np.array(confounds[1]["global_signal"])
        conf = np.concatenate([conf, gs[:, np.newaxis]], axis=1)
    dm = dm[keep]
    finite_mask = np.all(np.isfinite(dm), axis=0)
    beta = np.linalg.lstsq(conf[keep], dm[:, finite_mask], rcond=None)[0]
    dm[:, finite_mask] = dm[:, finite_mask] - conf[keep] @ beta
    if z:
        dm = np.nan_to_num(zscore(dm, axis=0))
    return dm, keep


def saved_beta_prep(
    dm,
    confounds,
    cortical_mask,
    z=True,
    mask=True,
    gsr=False,
    beta=None,
    saved_beta_fn=None,
):
    assert not ((beta is None) and (saved_beta_fn is None))
    Warning("This is only applicable for default processing now")

    def get_beta(dm, confounds, cortical_mask=None, gsr=False, mask=True):
        if mask and cortical_mask is not None:
            dm = dm[:, cortical_mask]
        conf = confounds[0]
        if gsr:
            gs = np.array(confounds[1]["global_signal"])
            conf = np.concatenate([conf, gs[:, np.newaxis]], axis=1)
        finite_mask = np.all(np.isfinite(dm), axis=0)
        beta = np.linalg.lstsq(conf, dm[:, finite_mask], rcond=None)[0]
        return beta

    def prep_with_saved_betas(
        dm, confounds, beta, cortical_mask=None, z=True, mask=True
    ):
        if mask and cortical_mask is not None:
            dm = dm[:, cortical_mask]
        conf = confounds[0]
        finite_mask = np.all(np.isfinite(dm), axis=0)
        dm[:, finite_mask] = dm[:, finite_mask] - conf @ beta
        if z:
            dm = np.nan_to_num(zscore(dm, axis=0))
        return dm

    if beta is None:
        beta = get_beta(dm, confounds, cortical_mask=cortical_mask, gsr=gsr, mask=mask)
        os.makedirs(os.path.dirname(saved_beta_fn), exist_ok=True)
        np.save(saved_beta_fn, beta)
    dm = prep_with_saved_betas(
        dm, confounds, beta, cortical_mask=cortical_mask, z=z, mask=mask
    )
    return dm


def get_prep(name, **kwargs):
    if name.endswith("-gsr"):
        gsr = True
        name = name[:-4]
    else:
        gsr = False

    prep = {
        "default": default_prep,
        "scrub": scrub_prep,
        "advanced_scrub": advanced_scrub_prep,
        "basic": basic_prep,
        "none": None,
        "saved_beta": saved_beta_prep,
    }[name]
    if gsr:
        prep = partial(prep, gsr=True)
    if kwargs:
        prep = partial(prep, **kwargs)
    return prep

class Dataset:
    def __init__(
        self,
        name,
        dl_source,
        root_dir,
        space,
        resample,
        mask=None,
        surface_space=None,
        surface_resample=None,
        volume_space=None,
        volume_resample=None,
        prep="default",
        fp_version="20.2.7",
    ):
        self.name = name

        self.dl_source = dl_source
        self.root_dir = root_dir

        self.dl_dset = DatasetManager(
            self.name, root=self.root_dir, source=self.dl_source
        )

        if not hasattr(self, "rename_func"):
            self.rename_func = None

        # if self.dl_source is None:
        #     if self.root_dir is not None:
        #         self.dl_dset = LocalDataset(self.name, self.root_dir)
        #     else:
        #         try:
        #             self.dl_dset = LocalDataset(self.name, self.root_dir)
        #         except AssertionError as e:
        #             raise RuntimeError(
        #                 "Dataset not found locally and `dl_source` not " "specified."
        #             ) from e
        # else:
        #     self.dl_dset = DefaultDataset(self.name, self.dl_source, self.root_dir)

        self.mask = mask
        self.fp_version = fp_version
        self.surface_space = surface_space
        self.volume_space = volume_space
        self.surface_resample = surface_resample
        self.volume_resample = volume_resample
        if space is not None:
            if not isinstance(space, (tuple, list)):
                space = [space]
            for sp in space:
                if sp in SURFACE_SPACES and self.surface_space is None:
                    self.surface_space = sp
                elif sp in VOLUME_SPACES and self.volume_space is None:
                    self.volume_space = sp
                else:
                    raise ValueError(f"space {sp} not recognized.")

        if resample is not None:
            if not isinstance(resample, (tuple, list)):
                resample = [resample]
            for resamp in resample:
                if resamp in SURFACE_RESAMPLES and self.surface_resample is None:
                    self.surface_resample = resamp
                elif resamp in VOLUME_RESAMPLES and self.volume_resample is None:
                    self.volume_resample = resamp
                else:
                    raise ValueError(f"Resampling method {resamp} not recognized.")

        self.prep = prep

        if self.rename_func is None:
            self.renaming = self.dl_dset.get("rename.json.gz")

        self.subject_sets = {}
        for fn in sorted(
            glob(os.path.join(self.dl_dset.root, "subject_sets", "*.txt"))
        ):
            task = os.path.basename(fn)[:-4]
            with open(fn) as f:
                self.subject_sets[task] = f.read().splitlines()

    def load_data(
        self, sid, task, run, lr, space, resample, fp_version=None, 
    ):
        if isinstance(lr, str):
            if lr == "lr":
                dm = np.concatenate(
                    [
                        self.load_data(sid, task, run, lr_, space, resample, fp_version)
                        for lr_ in "lr"
                    ],
                    axis=1,
                )
                return dm
            elif lr.lower() == "aseg_subcortex":
                lr = return_aseg_labels()  # Get all aseg rois in a list
            elif lr.lower() == "tian_subcortex":
                lr = "Tian_Subcortex"
        if isinstance(lr, (tuple, list)):
            dm = np.concatenate(
                [
                    self.load_data(sid, task, run, roi, space, resample, fp_version)
                    for roi in lr
                ],
                axis=1,
            )
            return dm
        if fp_version is None:
            fp_version = self.fp_version
        if lr in ["l", "r"]:
            lr = f"{lr}-cerebrum"
        if self.rename_func is not None:
            fn = [
                fp_version,
                "resampled",
                space,
                lr,
                resample,
                self.rename_func(sid, task, run),
            ]
        elif self.renaming is None:
            fn = [
                fp_version,
                "resampled",
                space,
                lr,
                resample,
                f"sub-{sid}_task-{task}_run-{run:02d}.npy",
            ]
        else:
            fn = [
                fp_version,
                "renamed",
                space,
                lr,
                resample,
                f"sub-{sid}_task-{task}_run-{run:02d}.npy",
            ]
            fn = self.renaming["/".join(fn)].split("/")

        dm = self.dl_dset.get(fn, on_missing="raise")
        if isinstance(dm, list):
            dm = np.concatenate(
                [_load_file(f).astype(np.float64) for f in dm], axis=0
            )
        elif isinstance(dm, np.ndarray):
            dm = dm.astype(np.float64)
        return dm

    def load_saved_betas(
        self,
        sid,
        task,
        run,
        lr,
        space,
        resample,
        fp_version=None,
        saved_beta_path=None,
        return_fn=False,
    ):
        if lr == "lr":
            beta = np.concatenate(
                [
                    self.load_saved_betas(
                        sid, task, run, lr_, space, resample, fp_version, saved_beta_path
                    )
                    for lr_ in "lr"
                ],
                axis=1,
            )
            return beta
        if fp_version is None:
            fp_version = self.fp_version
        if lr in ["l", "r"]:
            lr = f"{lr}-cerebrum"
        if self.rename_func is not None:
            fn_parts = [fp_version, "resampled", space, lr, resample, self.rename_func(sid, task, run)]
        elif self.renaming is None:
            fn_parts = [fp_version, "resampled", space, lr, resample, f"sub-{sid}_task-{task}_run-{run:02d}.npy"]
        else:
            key = f"{fp_version}/renamed/{space}/{lr}/{resample}/sub-{sid}_task-{task}_run-{run:02d}.npy"
            fn_parts = self.renaming[key].split("/")
        beta_fn = (
            os.path.join(saved_beta_path, *fn_parts)
            .replace(".npy", "_beta.npy")
            .replace("*", "0")
        )
        if return_fn:
            return beta_fn
        beta = np.load(beta_fn)
        return beta

    def load_confounds(self, sid, task, run, fp_version=None, return_fn=False):
        if fp_version is None:
            fp_version = self.fp_version
        suffix_li = [
            "desc-confounds_timeseries.npy",
            "desc-confounds_timeseries.tsv",
            "desc-mask_timeseries.npy",
        ]
        output = []
        fns = []
        for suffix in suffix_li:
            if self.rename_func is not None:
                fn = [
                    fp_version,
                    "confounds",
                    self.rename_func(sid, task, run, "_" + suffix),
                ]
            elif self.renaming is None:
                fn = [
                    fp_version,
                    "confounds",
                    f"sub-{sid}_task-{task}_run-{run}_{suffix}",
                ]
            else:
                fn = [
                    fp_version,
                    "renamed_confounds",
                    f"sub-{sid}_task-{task}_run-{run:02d}_{suffix}",
                ]
                fn = self.renaming["/".join(fn)].split("/")
            if return_fn:
                fns.append(os.path.join(*fn))
            else:
                o = self.dl_dset.get(fn, on_missing="raise")
                if isinstance(o, list):
                    loaded = [_load_file(f) for f in o]
                    if isinstance(loaded[0], np.ndarray):
                        o = np.concatenate(loaded, axis=0)
                    else:
                        import pandas as pd
                        o = pd.concat(loaded, axis=0, ignore_index=True)
                output.append(o)

        if return_fn:
            return fns
        else:
            return output

    def load_design(self, sid, task, run, fp_version=None):
        if fp_version is None:
            fp_version = self.fp_version
        suffix = "design.json"
        if self.rename_func is not None:
            fn = [
                fp_version,
                "design",
                self.rename_func(sid, task, run, "_" + suffix),
            ]
        elif self.renaming is None:
            fn = [
                fp_version,
                "design",
                f"sub-{sid}_task-{task}_run-{run:02d}_{suffix}",
            ]
        else:
            fn = [
                fp_version,
                "renamed_design",
                f"sub-{sid}_task-{task}_run-{run:02d}_{suffix}",
            ]
            fn = self.renaming["/".join(fn)].split("/")
        output = self.dl_dset.get(fn, on_missing="raise")
        return output

    def load_contrasts(
        self,
        sid,
        task,
        run,
        lr,
        kind="t",
        space=None,
        resample=None,
        prep=None,
        force_volume=False,
        fp_version=None,
    ):
        if force_volume:
            space_kind = "volume"
        else:
            space_kind = guess_surface_volume(space, resample, lr)
        if space is None:
            space = {
                "surface": self.surface_space,
                "volume": self.volume_space,
            }[space_kind]
        if resample is None:
            resample = {
                "surface": self.surface_resample,
                "volume": self.volume_resample,
            }[space_kind]
        if prep is None:
            prep = self.prep
        if fp_version is None:
            fp_version = self.fp_version
        suffix = f"{kind}.npy"
        fn = [
            fp_version,
            "contrasts",
            space,
            f"{lr}-cerebrum",
            resample,
            prep,
            f"sub-{sid}_task-{task}_run-{run:02d}_{suffix}",
        ]
        output = self.dl_dset.get(fn, on_missing="raise")
        return output

    def _lr_path(self, lr):
        """Normalize lr to a single path component for globbing."""
        if isinstance(lr, (tuple, list)):
            lr = lr[0]
        if lr == "lr":
            return "l-cerebrum"
        if lr in ["l", "r"]:
            return f"{lr}-cerebrum"
        return lr

    def _list_sids(self, sid, task, run, lr, space, resample, fp_version):
        """Return sorted list of available subject IDs by globbing the dataset."""
        lr_path = self._lr_path(lr)
        run_str = f"{run:02d}" if isinstance(run, int) else run
        if self.rename_func is not None:
            basename_pattern = self.rename_func(sid, task, run_str)
            fns = glob(os.path.join(
                self.dl_dset.root, fp_version, "resampled", space, lr_path, resample,
                basename_pattern,
            ))
            return sorted({
                m.group(1) for f in fns
                if (m := re.search(r"sub-([^_]+)_", os.path.basename(f)))
            })
        elif self.renaming is None:
            pattern = os.path.join(
                self.dl_dset.root, fp_version, "resampled", space, lr_path, resample,
                f"sub-{sid}_task-{task}_run-{run_str}.npy",
            )
            return sorted({
                m.group(1) for f in glob(pattern)
                if (m := re.search(r"sub-([^_]+)_task-", os.path.basename(f)))
            })
        else:
            from fnmatch import fnmatch
            key_pattern = f"{fp_version}/renamed/{space}/{lr_path}/{resample}/sub-{sid}_task-{task}_run-{run_str}.npy"
            return sorted({
                m.group(1) for key in self.renaming
                if fnmatch(key, key_pattern) and (m := re.search(r"sub-([^_]+)_task-", key))
            })

    def _list_tasks(self, sid, task, run, lr, space, resample, fp_version):
        """Return sorted list of available task names by globbing the dataset."""
        lr_path = self._lr_path(lr)
        run_str = f"{run:02d}" if isinstance(run, int) else run
        if self.rename_func is not None:
            basename_pattern = self.rename_func(sid, task, run_str)
            fns = glob(os.path.join(
                self.dl_dset.root, fp_version, "resampled", space, lr_path, resample,
                basename_pattern,
            ))
            return sorted({
                m.group(1) for f in fns
                if (m := re.search(r"_task-([^_]+)_", os.path.basename(f)))
            })
        elif self.renaming is None:
            pattern = os.path.join(
                self.dl_dset.root, fp_version, "resampled", space, lr_path, resample,
                f"sub-{sid}_task-{task}_run-{run_str}.npy",
            )
            return sorted({
                m.group(1) for f in glob(pattern)
                if (m := re.search(r"_task-([^_]+)_run-", os.path.basename(f)))
            })
        else:
            from fnmatch import fnmatch
            key_pattern = f"{fp_version}/renamed/{space}/{lr_path}/{resample}/sub-{sid}_task-{task}_run-{run_str}.npy"
            return sorted({
                m.group(1) for key in self.renaming
                if fnmatch(key, key_pattern) and (m := re.search(r"_task-([^_]+)_run-", key))
            })

    def _list_runs(self, sid, task, lr, space, resample, fp_version):
        """Return sorted list of available run numbers by globbing the dataset."""
        lr_path = self._lr_path(lr)

        if self.rename_func is not None:
            basename_pattern = self.rename_func(sid, task, '*')
            fns = sorted(glob(os.path.join(
                self.dl_dset.root, fp_version, "resampled", space, lr_path, resample,
                basename_pattern,
            )))
            runs = []
            for fn in fns:
                m = re.search(r"_run-(\d+)\.npy$", os.path.basename(fn))
                if m:
                    runs.append(int(m.group(1)))
            return runs
        elif self.renaming is None:
            pattern = os.path.join(
                self.dl_dset.root,
                fp_version,
                "resampled",
                space,
                lr_path,
                resample,
                f"sub-{sid}_task-{task}_run-*.npy",
            )
            fns = sorted(glob(pattern))
            runs = []
            for fn in fns:
                m = re.search(r"_run-(\d+)\.npy$", os.path.basename(fn))
                if m:
                    runs.append(int(m.group(1)))
            return runs
        else:
            # Renaming dict case: search keys matching the pattern
            prefix = f"{fp_version}/renamed/{space}/{lr_path}/{resample}/sub-{sid}_task-{task}_run-"
            runs = []
            for key in self.renaming:
                if key.startswith(prefix) and key.endswith(".npy"):
                    run_str = key[len(prefix) : -4]
                    try:
                        runs.append(int(run_str))
                    except ValueError:
                        pass
            return sorted(runs)

    def get_data(
        self,
        sid,
        task,
        run,
        lr,
        space=None,
        resample=None,
        mask=None,
        prep=None,
        fp_version=None,
        force_volume=False,
        prep_kwargs=None,
        slicer=None,
    ):
        if isinstance(run, (tuple, list)):
            ret = [
                self.get_data(
                    sid,
                    task,
                    run_,
                    lr,
                    space,
                    resample,
                    mask,
                    prep,
                    fp_version,
                    force_volume,
                    prep_kwargs,
                )
                for run_ in run
            ]
            if isinstance(ret[0], tuple):
                n = len(ret[0])
                ret = tuple(
                    [
                        np.concatenate([ret_[i] for ret_ in ret], axis=0)
                        for i in range(n)
                    ]
                )
            elif isinstance(ret[0], np.ndarray):
                ret = np.concatenate(ret, axis=0)
            return ret

        if force_volume:
            space_kind = "volume"
        else:
            space_kind = guess_surface_volume(space, resample, lr[0])
        if space is None:
            space = {
                "surface": self.surface_space,
                "volume": self.volume_space,
            }[space_kind]
        if resample is None:
            resample = {
                "surface": self.surface_resample,
                "volume": self.volume_resample,
            }[space_kind]
        if prep is None:
            prep = self.prep
        if fp_version is None:
            fp_version = self.fp_version
        if slicer is None:
            slicer = getattr(self, "slicer", None)

        if isinstance(sid, str) and "*" in sid:
            sids = self._list_sids(sid, task, run, lr, space, resample, fp_version)
            if not sids:
                raise RuntimeError(f"No subjects found matching sid='{sid}'.")
            ret = [
                self.get_data(s, task, run, lr, space, resample, mask, prep,
                              fp_version, force_volume, prep_kwargs, slicer)
                for s in sids
            ]
            if isinstance(ret[0], tuple):
                return tuple([np.concatenate([r[i] for r in ret], axis=0) for i in range(len(ret[0]))])
            return np.concatenate(ret, axis=0)

        if isinstance(task, (tuple, list)) or (isinstance(task, str) and "*" in task):
            if isinstance(task, str):
                tasks = self._list_tasks(sid, task, run, lr, space, resample, fp_version)
                if not tasks:
                    raise RuntimeError(f"No tasks found matching task='{task}'.")
            else:
                tasks = task
            ret = [
                self.get_data(sid, t, run, lr, space, resample, mask, prep,
                              fp_version, force_volume, prep_kwargs, slicer)
                for t in tasks
            ]
            if isinstance(ret[0], tuple):
                return tuple([np.concatenate([r[i] for r in ret], axis=0) for i in range(len(ret[0]))])
            return np.concatenate(ret, axis=0)

        if isinstance(run, str) and "*" in run:
            runs = self._list_runs(sid, task, lr, space, resample, fp_version)
            if not runs:
                raise RuntimeError(
                    f"No runs found for sid={sid}, task={task} with the given parameters."
                )
            return self.get_data(
                sid, task, runs, lr, space, resample, mask, prep,
                fp_version, force_volume, prep_kwargs, slicer,
            )

        dm = self.load_data(sid, task, run, lr, space, resample, fp_version)
        confounds = self.load_confounds(sid, task, run, fp_version)
        if space_kind == "surface":
            if lr == "lr":
                cortical_mask = np.concatenate(
                    [get_mask(lr_, space) for lr_ in "lr"], axis=0
                )
            else:
                cortical_mask = get_mask(lr, space)
        else:
            cortical_mask = None

        if prep_kwargs is None:
            prep_kwargs = {}
        mask = self.mask if mask is None else mask
        if mask is not None:
            prep_kwargs["mask"] = mask
        new_prep_kwargs = prep_kwargs.copy()
        if prep == "saved_beta":
            if not prep_kwargs["saved_beta_path"]:
                raise ValueError("Expect a valid saved_beta_path to be in prep_kwargs")
            else:
                if prep_kwargs["load_beta"]:
                    new_prep_kwargs["beta"] = self.load_saved_betas(
                        sid,
                        task,
                        run,
                        lr,
                        space,
                        resample,
                        fp_version,
                        saved_beta_path=prep_kwargs["saved_beta_path"],
                    )
                else:
                    new_prep_kwargs["saved_beta_fn"] = self.load_saved_betas(
                        sid,
                        task,
                        run,
                        lr,
                        space,
                        resample,
                        fp_version,
                        saved_beta_path=prep_kwargs["saved_beta_path"],
                        return_fn=True,
                    )
                del new_prep_kwargs["load_beta"], new_prep_kwargs["saved_beta_path"]
        if isinstance(prep, str):
            prep = get_prep(prep, **new_prep_kwargs)
        if slicer is not None:
            dm = slicer(dm, task, run)
            confounds = [slicer(c, task, run) for c in confounds]
        if prep is not None:
            dm = prep(dm, confounds, cortical_mask)
        return dm

    def _get_anatomical_data(self, sid, which, lr, mask, space, fp_version):
        if fp_version is None:
            fp_version = self.fp_version
        if space is None:
            space = self.surface_space
        fn = os.path.join(
            fp_version, "anatomy", space, "overlap", which, f"{sid}_{lr}h.npy"
        )
        d = self.dl_dset.get(fn, on_missing="raise")
        d = d.astype(np.float64)
        if mask is not False and mask is not None:
            if isinstance(mask, np.ndarray):
                cortical_mask = mask
            else:
                cortical_mask = get_mask(lr, space)
            d = d[cortical_mask]
        return d

    def morphometry(self, sid, which, lr, mask=True, space=None, fp_version=None):
        return self._get_anatomical_data(
            sid=sid, which=which, lr=lr, mask=mask, space=space, fp_version=fp_version
        )

    def parcellation(self, sid, which, lr, mask=True, space=None, fp_version=None):
        return self._get_anatomical_data(
            sid=sid,
            which=which + ".annot",
            lr=lr,
            mask=mask,
            space=space,
            fp_version=fp_version,
        )


class Bologna(Dataset):
    def __init__(
        self,
        space=["onavg-ico32", "mni-4mm"],
        resample=["1step_pial_overlap", "1step_linear_overlap"],
        prep="default",
        fp_version="20.2.7",
        name="bologna",
        root_dir=None,
        dl_source=None,
    ):
        super().__init__(
            name,
            dl_source=dl_source,
            root_dir=root_dir,
            space=space,
            resample=resample,
            prep=prep,
            fp_version=fp_version,
        )
        self.subjects = [f"{_+1:02d}" for _ in range(69)]
        self.tasks = ["rest"]

class Bellaria(Dataset):
    def __init__(
        self,
        space=["onavg-ico32", "mni-4mm"],
        resample=["1step_pial_overlap", "1step_linear_overlap"],
        prep="default",
        fp_version="20.2.7",
        name="bellaria",
        root_dir="/dartfs/rc/lab/H/HaxbyLab/yuqi/Bellaria/data/nb-data/bellaria/",
        dl_source=None,
    ):
        super().__init__(
            name,
            dl_source=dl_source,
            root_dir=root_dir,
            space=space,
            resample=resample,
            prep=prep,
            fp_version=fp_version,
        )
        self.subjects = ["100"]
        self.tasks = ["rs1", "rsmirror", "selfknown", "landscapeunknown"]
    def rename_func(self, sid, task, run, suffix=".npy"):
        basename = f"sub-{sid}_task-{task}{suffix}"
        return basename

class Forrest(Dataset):
    """The Forrest dataset.

    This dataset contains fMRI responses while participants passively
    viewed the audiovisual movie *Forrest Gump* (1994).

    See Sengupta et al. (2016) in the References for more details.

    References
    ----------
    https://doi.org/10.1038/sdata.2016.93
    https://datasets.datalad.org/?dir=/studyforrest
    https://www.studyforrest.org/
    """

    def __init__(
        self,
        space=["onavg-ico32", "mni-4mm"],
        resample=["1step_pial_overlap", "1step_linear_overlap"],
        prep="default",
        fp_version="20.2.7",
        name="forrest",
        root_dir=None,
        dl_source="https://gin.g-node.org/neuroboros/forrest",
    ):
        super().__init__(
            name,
            dl_source=dl_source,
            root_dir=root_dir,
            space=space,
            resample=resample,
            prep=prep,
            fp_version=fp_version,
        )
        self.TR = 2.0
        self.subjects = [
            "01",
            "02",
            "03",
            "04",
            "05",
            "06",
            "09",
            "10",
            "14",
            "15",
            "16",
            "17",
            "18",
            "19",
            "20",
        ]
        self.tasks = [
            "forrest",
            "movielocalizer",
            "objectcategories",
            "retmapccw",
            "retmapclw",
            "retmapcon",
            "retmapexp",
        ]


class Dalmatians(Dataset):
    def __init__(
        self,
        space=["onavg-ico32", "mni-4mm"],
        resample=["1step_pial_overlap", "1step_linear_overlap"],
        prep="default",
        fp_version="20.2.7",
        name="dalmatians",
        root_dir=None,
        dl_source=None,
    ):
        super().__init__(
            name,
            dl_source=dl_source,
            root_dir=root_dir,
            space=space,
            resample=resample,
            prep=prep,
            fp_version=fp_version,
        )
        self.subjects = [
            "AB033",
            "AB034",
            "AB035",
            "AB036",
            "AB037",
            "AB038",
            "AB039",
            "AB041",
            "AB042",
            "AB043",
            "AB053",
            "AO003",
            "AO004",
            "AO005",
            "AO006",
            "AO007",
            "AO008",
            "AO009",
            "AO010",
            "AO011",
            "AO027",
            "AV012",
            "AV013",
            "AV014",
            "AV015",
            "AV016",
            "AV017",
            "AV018",
            "AV019",
            "AV022",
            "AV032",
            "VD044",
            "VD045",
            "VD046",
            "VD047",
            "VD048",
            "VD049",
            "VD050",
            "VD051",
            "VD052",
            "VO020",
            "VO021",
            "VO023",
            "VO024",
            "VO025",
            "VO026",
            "VO028",
            "VO029",
            "VO030",
            "VO031",
        ]
        self.tasks = ["dalmatians", "scrambled"]


class SpaceTop(Dataset):
    def __init__(
        self,
        space=["onavg-ico32", "mni-2mm"],
        resample=["1step_pial_overlap", "1step_linear_overlap"],
        prep="default",
        fp_version="23.2.0",
        name="spacetop",
        root_dir=None,
        dl_source=None,
    ):
        super().__init__(
            name,
            dl_source=dl_source,
            root_dir=root_dir,
            space=space,
            resample=resample,
            prep=prep,
            fp_version=fp_version,
        )
        self.tasks = ["alignvideo", "faces"]

    def rename_func(self, sid, task, run, suffix=".npy"):
        "sub-0065_ses-01_task-alignvideo_acq-mb8_run-01.npy"
        if task == "alignvideo":  # 4 + 4 + 3 + 2
            if run in [1, 2, 3, 4]:
                ses, run_ = "01", run
            elif run in [5, 6, 7, 8]:
                ses, run_ = "02", run - 4
            elif run in [9, 10, 11]:
                ses, run_ = "03", run - 8
            elif run in [12, 13]:
                ses, run_ = "04", run - 11
            basename = f"sub-{sid}_ses-{ses}_task-alignvideo_acq-mb8"
        else:
            raise ValueError(f"Task {task} not recognized.")
        basename = basename + f"_run-{run_:02d}{suffix}"
        # if suffix == ".npy":
        #     basename = basename + f"_run-{run:02d}{suffix}"
        # else:
        #     basename = basename + f"_run-{run:d}{suffix}"
        return basename

    def slicer(self, dm, task, run):
        if task != "alignvideo":
            return dm
        boundaries = {
            1: [[17, 130], [207, 638], [714, 847], [923, 1007]],
            2: [[17, 354], [431, 555], [632, 1162], [1238, 1304]],
            3: [[17, 248], [325, 453], [530, 575], [652, 949]],
            4: [[17, 326], [403, 1140]],
            5: [[17, 75], [152, 307], [384, 626], [702, 769]],
            6: [[17, 276], [352, 805], [881, 1324], [1401, 1787]],
            7: [[17, 270], [346, 736], [813, 871], [948, 1085]],
            8: [[17, 120], [196, 300], [377, 695], [771, 843]],
            9: [[17, 476], [553, 599], [675, 741], [817, 1086]],
            10: [[17, 339], [415, 604], [680, 1108], [1184, 1261]],
            11: [[17, 247], [324, 487], [563, 991]],
            12: [[17, 127], [204, 594], [670, 794], [871, 1192]],
            13: [[17, 101], [178, 340], [417, 719], [795, 854]],
        }[run]
        new_dm = []
        for start, end in boundaries:
            new_dm.append(dm[start:end])
        new_dm = np.concatenate(new_dm, axis=0)
        return new_dm

class CamCAN(Dataset):
    def __init__(
        self,
        space=["onavg-ico32", "mni-4mm"],
        resample=["1step_pial_overlap", "1step_linear_overlap"],
        prep="default",
        fp_version="20.2.7",
        name="camcan",
        root_dir=None,
        dl_source=None,
    ):
        super().__init__(
            name,
            dl_source=dl_source,
            root_dir=root_dir,
            space=space,
            resample=resample,
            prep=prep,
            fp_version=fp_version,
        )
        self.tasks = ["bang", "rest", "smt"]

        mod_dir = os.path.dirname(os.path.realpath(__file__))
        for task in ["bang", "rest", "smt"]:
            with open(os.path.join(mod_dir, f"camcan_{task}.txt")) as f:
                self.subject_sets[task] = f.read().splitlines()


class ID1000(Dataset):
    def __init__(
        self,
        space=["onavg-ico32", "mni-4mm"],
        resample=["1step_pial_overlap", "1step_linear_overlap"],
        prep="default",
        fp_version="20.2.7",
        name="id1000",
        root_dir=None,
        dl_source=None,
    ):
        super().__init__(
            name,
            dl_source=dl_source,
            root_dir=root_dir,
            space=space,
            resample=resample,
            prep=prep,
            fp_version=fp_version,
        )
        self.tasks = ["moviewatching"]

        mod_dir = os.path.dirname(os.path.realpath(__file__))
        with open(os.path.join(mod_dir, f"id1000.txt")) as f:
            self.subjects = f.read().splitlines()


class Raiders(Dataset):
    """The Raiders dataset collected with the Siemens scanner.

    This dataset contains fMRI responses while participants passively
    viewed the audiovisual movie *Raiders of the Lost Ark* (1981).

    See Nastase (2018) in the References for more details.

    This was referred to as "Sraiders dataset" in Jiahui et al. 2023 eLife
    References
    ----------
    https://www.proquest.com/docview/2018905893/abstract/F07E13FBBC234A93PQ/1
    """

    def __init__(
        self,
        space=["onavg-ico32", "mni-4mm"],
        resample=["1step_pial_overlap", "1step_linear_overlap"],
        prep="default",
        fp_version="23.2.0",
        name="raiders",
        root_dir=None,
        dl_source=None,
    ):
        super().__init__(
            name,
            dl_source=dl_source,
            root_dir=root_dir,
            space=space,
            resample=resample,
            prep=prep,
            fp_version=fp_version,
        )
        self.tasks = ["raiders", "actions"]
        self.TR = 1.0
        self.subjects = [
            "sid000005",
            "sid000007",
            "sid000009",
            "sid000010",
            "sid000012",
            "sid000013",
            "sid000020",
            "sid000021",
            "sid000024",
            "sid000029",
            "sid000034",
            "sid000052",
            "sid000102",
            "sid000114",
            "sid000120",
            "sid000134",
            "sid000142",
            "sid000278",
            "sid000416",
            "sid000433",
            "sid000499",
            "sid000522",
            "sid000535",
        ]

    def slicer(self, data, task, run):
        if task == "raiders":  # stimulus overlap between runs
            if run == 1:
                data = data[:-10]
            elif run == 4:
                data = data[10:]
            elif run in [2, 3]:
                data = data[10:-10]
            else:
                raise ValueError(f"Run {run} not recognized.")
        return data

    def rename_func(self, sid, task, run, suffix=".npy"):
        if task == "raiders":
            basename = f"sub-{sid}_ses-raiders_task-movie"
        elif task == "actions":
            if run in [1, 2, 3, 4]:
                basename = f"sub-{sid}_ses-actions1_task-actions"
            elif run in [5, 6, 7, 8]:
                basename = f"sub-{sid}_ses-actions2_task-actions"
                run -= 4
        else:
            raise ValueError(f"Task {task} not recognized.")
        if suffix == ".npy":
            basename = basename + f"_run-{run:02d}{suffix}"
        else:
            basename = basename + f"_run-{run:d}{suffix}"
        return basename


class PhilipsRaiders(Dataset):
    """The Raiders dataset collected using the Philips scanner.

    This dataset contains fMRI responses while participants passively
    viewed the audiovisual movie *Raiders of the Lost Ark* (1981).

    See Haxby et al. (2011) and Guntupalli et al. (2016) in the References
    for more details.

    References
    ----------
    https://doi.org/10.1016/j.neuron.2011.08.026
    https://doi.org/10.1093/cercor/bhw068
    https://datasets.datalad.org/?dir=/labs/haxby/raiders
    """

    def __init__(
        self,
        space=["onavg-ico32", "mni-4mm"],
        resample=["1step_pial_overlap", "1step_linear_overlap"],
        prep="default",
        fp_version="20.2.7",
        name="raiders",
        root_dir=None,
        dl_source=None,
    ):
        super().__init__(
            name,
            dl_source=dl_source,
            root_dir=root_dir,
            space=space,
            resample=resample,
            prep=prep,
            fp_version=fp_version,
        )


class Budapest(Dataset):
    """The Budapest dataset.

    This dataset contains fMRI responses while participants passively
    viewed the audiovisual movie *The Grand Budapest Hotel* (2014).

    See Visconti di Oleggio Castello et al. (2020) in the References
    for more details.

    References
    ----------
    https://doi.org/10.1038/s41597-020-00735-4
    https://datasets.datalad.org/?dir=/labs/gobbini/budapest
    https://openneuro.org/datasets/ds003017
    https://doi.org/10.18112/openneuro.ds003017.v1.0.3
    """

    def __init__(
        self,
        space=["onavg-ico32", "mni-4mm"],
        resample=["1step_pial_overlap", "1step_linear_overlap"],
        prep="default",
        fp_version="23.2.0",
        name="budapest",
        root_dir=None,
        dl_source=None,
    ):
        super().__init__(
            name,
            dl_source=dl_source,
            root_dir=root_dir,
            space=space,
            resample=resample,
            prep=prep,
            fp_version=fp_version,
        )
        self.TR = 1.0
        self.tasks = ["budapest", "hyperface", "localizer"]
        self.subjects = [
            "sid000005",
            "sid000007",
            "sid000009",
            "sid000010",
            "sid000013",
            "sid000020",
            "sid000021",
            "sid000024",
            "sid000029",
            "sid000034",
            "sid000052",
            "sid000114",
            "sid000120",
            "sid000134",
            "sid000142",
            "sid000278",
            "sid000416",
            "sid000499",
            "sid000522",
            "sid000535",
            "sid000560",
        ]

    def rename_func(self, sid, task, run, suffix=".npy"):
        """
        Renames the file base to the original data convention instead of by total runs
        Returns
        -------
        """

        # timing_dir = os.path.expanduser('~/hyperface/timing')  # commented out dependency
        hyperface_runs = [2, 3, 4, 6, 7, 8]
        # --- Task-specific renaming rules ---
        if task == "budapest":
            new_task = "movie"
            new_run = run
            new_ses = "budapest"
            assert new_run <= 5, f"Invalid run {run} for budapest movie"

        elif task == "localizer":
            run_map = {
                1: ("1", "1"),
                2: ("1", "5"),
                3: ("2", "1"),
                4: ("2", "5"),
                # for some reason the resampled data had run-01 but confounds have run-1...
                # so I had to use wildcard below
            }
            new_task = "localizer"
            new_ses, new_run = run_map[run]
        elif task == "visualmemory":
            run_ = hyperface_runs.index(run) + 1
            new_task = "hyperface"
            raise NotImplementedError(
                "The hyperface renaming is inaccurate, please ignore it for now."
            )
        else:
            raise ValueError(f"Unrecognized task '{task}' (run={run})")

        # --- Construct standardized name ---
        basename = f"sub-{sid}_ses-{new_ses}_task-{new_task}_run-*{new_run}{suffix}"
        return basename


class HCA(Dataset):
    def __init__(
        self,
        space=["onavg-ico32"],
        resample=["msmsulc_uncleaned"],
        prep="default",
        fp_version='HCA2.0',
        name="HCA",
        root_dir=None,
        dl_source=None,
    ):
        super().__init__(
            name,
            dl_source=dl_source,
            root_dir=root_dir,
            space=space,
            resample=resample,
            prep=prep,
            fp_version=fp_version,
        )
        self.tasks = ["restap", "restpa", "caritpa", "facenamepa", "vismotorpa"]

    def load_confounds(self, sid, task, run, fp_version=None):
        if fp_version is None:
            fp_version = self.fp_version
        suffix_li = [
            "desc-confounds_timeseries.npy",
        ]
        output = []
        for suffix in suffix_li:
            if self.rename_func is not None:
                fn = [
                    fp_version,
                    "confounds",
                    self.rename_func(sid, task, run, "_" + suffix),
                ]
            elif self.renaming is None:
                fn = [
                    fp_version,
                    "confounds",
                    f"sub-{sid}_task-{task}_run-{run}_{suffix}",
                ]
            else:
                fn = [
                    fp_version,
                    "renamed_confounds",
                    f"sub-{sid}_task-{task}_run-{run:02d}_{suffix}",
                ]
                fn = self.renaming["/".join(fn)].split("/")
            o = self.dl_dset.get(fn, on_missing="raise")
            output.append(o)
        return output

    def rename_func(self, sid, task, run, suffix=".npy"):
        basename = f"sub-{sid}_ses-V1_task-{task}_run-{run:02d}{suffix}"
        return basename

class MonkeyKingdom(Dataset):
    def __init__(
        self,
        space=["onavg-ico32", "mni-4mm"],
        resample=["1step_pial_overlap", "1step_linear_overlap"],
        prep="default",
        fp_version="20.2.7",
        name="monkey-kingdom",
        root_dir=None,
        dl_source=None,
    ):
        super().__init__(
            name,
            dl_source=dl_source,
            root_dir=root_dir,
            space=space,
            resample=resample,
            prep=prep,
            fp_version=fp_version,
        )
        self.tasks = ["monkey", "rest", "localizer", "language"]
        self.subjects = [
            "sid001123",
            "sid001293",
            "sid001294",
            "sid001678",
            "sid001784",
            "sid001830",
            "sid001835",
            "sid001986",
            "sid002015",
            "sid002161",
            "sid002180",
            "sid002317",
            "sid002325",
            "sid002406",
            "sid002414",
            "sid002435",
            "sid002446",
            "sid002449",
            "sid002454",
            "sid002471",
            "sid002499",
            "sid002509",
            "sid002519",
            "sid002570",
        ]

    def slicer(self, data, task, run):
        if task == "monkey":
            assert data.shape[0] == 955
            data = data[40:940]
        return data

class MonkeyKingdomEng(Dataset):
    def __init__(
        self,
        space=["onavg-ico32"],
        resample=["1step_pial_overlap"],
        prep="default",
        fp_version="24.1.0",
        name="monkey-kingdom-eng",
        root_dir="/dartfs/rc/lab/H/HaxbyLab/yuqi/psyc60_monkey_kingdom/data/monkey-kingdom-eng",
        dl_source=None,
    ):
        super().__init__(
            name,
            dl_source=dl_source,
            root_dir=root_dir,
            space=space,
            resample=resample,
            prep=prep,
            fp_version=fp_version,
        )
        self.tasks = ["monkey", "rest"]
        self.subjects = [
            'sid002042', 
            'sid002409', 
            'sid002470', 
            'sid002478', 
            'sid002596',
            'sid002918', 
            'sid003221', 
            'sid003222', 
            'sid003223', 
            'sid003224',
        ]

    def slicer(self, data, task, run):
        if task == "monkey":
            assert data.shape[0] == 955
            data = data[40:940]
        return data

class MonkeyAction(Dataset):
    def __init__(
        self,
        space=["onavg-ico32"],
        resample=["1step_pial_overlap"],
        prep="default",
        fp_version="24.1.0",
        name="monkey-action",
        root_dir="/dartfs/rc/lab/H/HaxbyLab/monkey_kingdom/MonkeyActions/data/monkey-action",
        dl_source=None,
    ):
        super().__init__(
            name,
            dl_source=dl_source,
            root_dir=root_dir,
            space=space,
            resample=resample,
            prep=prep,
            fp_version=fp_version,
        )
        self.tasks = ["actions"]
        self.subjects = [
            'sid001784',
            'sid001826',
            'sid002317',
            'sid002742',
            'sid002843',
            'sid002951',
            'sid002972',
            'sid003017',
            'sid003146',
            'sid003163',
            'sid003191',
            'sid003195',
            'sid003210',
            'sid003227',
            'sid003250',
            'sid003256',
            'sid003258',
            'sid003268',
            'sid003274',
        ]
    def rename_func(self, sid, task, run, suffix=".npy"):
        basename = f"sub-{sid}_ses-actions_task-{task}_run-{run:02d}{suffix}"
        return basename

class Life(Dataset):
    """The Life dataset.

    This dataset contains fMRI responses while participants passively
    viewed four audiovisual segments of the *Life* (2009) nature documentary
    ("life"), as well as fMRI responses while performing an attention task
    while viewing video clips of various animals performing different
    actions ("attention").

    During the "attention" session, participants were asked to attend to
    either the behavior ("beh") or taxonomy ("tax") of the animal in the
    video. Participants performed a 1-back repetition detection task for
    either the same behavior or same taxonomy category in two consecutive
    videos. Participants performed 5 runs for each task. In each run, there
    were 20 conditions (5 taxonomic categories x 4 behavioral categories).
    The 5 taxonomic categories were: primates, ungulates, birds, reptiles,
    and insects. The 4 behavioral categories were: eating, fighting,
    running, and swimming.

    The "life" data was collected with TR = 2.5 s and 3 mm isotropic
    voxels. The "attention" data was collected with TR = 2 s and 3 mm
    isotropic voxels.

    See Nastase et al. (2017, 2018) in the References for more details.

    References
    ----------
    https://doi.org/10.1093/cercor/bhx138
    https://doi.org/10.3389/fnins.2018.00316
    https://datasets.datalad.org/?dir=/labs/haxby/life
    https://datasets.datalad.org/?dir=/labs/haxby/attention
    https://openneuro.org/datasets/ds000233
    https://doi.org/10.18112/openneuro.ds000233.v1.0.1
    https://snastase.github.io/data/
    """

    def __init__(
        self,
        space=["onavg-ico32", "mni-4mm"],
        resample=["1step_pial_overlap", "1step_linear_overlap"],
        prep="default",
        fp_version="20.2.7",
        name="life",
        root_dir=None,
        dl_source="https://gin.g-node.org/neuroboros/life",
    ):
        super().__init__(
            name,
            dl_source=dl_source,
            root_dir=root_dir,
            space=space,
            resample=resample,
            prep=prep,
            fp_version=fp_version,
        )
        self.tasks = ["life", "tax", "beh"]
        self.subject_sets.update(
            {
                "attention": [
                    "rid000001",
                    "rid000012",
                    "rid000017",
                    "rid000024",
                    "rid000027",
                    "rid000031",
                    "rid000032",
                    "rid000033",
                    "rid000034",
                    "rid000036",
                    "rid000037",
                    "rid000041",
                ],
                "all": [
                    "rid000001",
                    "rid000005",
                    "rid000006",
                    "rid000009",
                    "rid000012",
                    "rid000014",
                    "rid000017",
                    "rid000019",
                    "rid000020",
                    "rid000024",
                    "rid000027",
                    "rid000031",
                    "rid000032",
                    "rid000033",
                    "rid000034",
                    "rid000036",
                    "rid000037",
                    "rid000038",
                    "rid000041",
                ],
            }
        )
        self.subjects = self.subject_sets["all"]
        self.contrasts = [
            "primate_eating",
            "primate_fighting",
            "primate_running",
            "primate_swimming",
            "ungulate_eating",
            "ungulate_fighting",
            "ungulate_running",
            "ungulate_swimming",
            "bird_eating",
            "bird_fighting",
            "bird_running",
            "bird_swimming",
            "reptile_eating",
            "reptile_fighting",
            "reptile_running",
            "reptile_swimming",
            "insect_eating",
            "insect_fighting",
            "insect_running",
            "insect_swimming",
            "primate",
            "ungulate",
            "bird",
            "reptile",
            "insect",
            "eating",
            "fighting",
            "running",
            "swimming",
        ]

    def slicer(self, data, task, run):
        """
        The duration of the 4 video stimuli for the "life" data are: 15:21.32,
        14:12.32, 15:28.33, 16:55.31. That is, 921.32, 852.32, 928.33, and
        1015.31 seconds, respectively. For runs 1, 2, and 4, the first 8 s of
        the video were skipped. For run 3, the first 8.6 seconds of the video
        were skipped.
        After accounting for the skipped video frames, the length of the
        videos (in TRs) are 365.328, 337.728, 367.892, 402.924, respectively.

        The 4 runs of the "life" data contain 374, 346, 377, and 412 volumes,
        respectively. That is, 935, 865, 942, and 1030 seconds, respectively.

        We remove the last few volumes, which hardly contain any responses
        even after accounting for the hemodynamic delay. One participant only
        has 366 and 338 volumes for the first two runs, respectively.
        We keep the same number of volumes for all participants for the first
        two runs, so that we can use the participant's data.
        """
        if task == "life":
            end = {1: 366, 2: 338, 3: 370, 4: 405}[run]
            data = data[:end]
        return data


class HBNSSI(Dataset):
    def __init__(
        self,
        space=["onavg-ico32", "mni-4mm"],
        resample=["1step_pial_overlap", "1step_linear_overlap"],
        prep="default",
        fp_version="23.2.0",
        name="hbn-ssi",
        root_dir=None,
        dl_source=None,
    ):
        super().__init__(
            name,
            dl_source=dl_source,
            root_dir=root_dir,
            space=space,
            resample=resample,
            prep=prep,
            fp_version=fp_version,
        )
        self.tasks = ["raiders", "matrix", "walle", "afewgoodmen"]
        self.subjects = [
            "0031121",
            "0031122",
            "0031123",
            "0031126",
            "0031127",
            "0031130",
            "0031131",
            "0031132",
            "0031133",
            "0031124",
            "0031125",
            "0031128",
            "0031129",
        ]


class WhiplashC1(Dataset):
    def __init__(
        self,
        space=["onavg-ico32", "mni-4mm"],
        resample=["1step_pial_overlap", "1step_linear_overlap"],
        prep="default",
        fp_version="20.2.7",
        name="whiplash-c1",
        root_dir=None,
        dl_source=None,
    ):
        super().__init__(
            name,
            dl_source=dl_source,
            root_dir=root_dir,
            space=space,
            resample=resample,
            prep=prep,
            fp_version=fp_version,
        )
        self.tasks = ["whiplash"]

    def rename_func(self, sid, task, run, suffix=".npy"):
        if task == "whiplash":
            assert run == 1
            if suffix == ".npy":
                basename = f"sub-{sid}_ses-3_task-movie_run-02" + suffix
            else:
                basename = f"sub-{sid}_ses-3_task-movie_run-2" + suffix
        else:
            raise ValueError(f"Task {task} not recognized.")
        return basename


class WhiplashC2(Dataset):
    def __init__(
        self,
        space=["onavg-ico32", "mni-4mm"],
        resample=["1step_pial_overlap", "1step_linear_overlap"],
        prep="default",
        fp_version="23.2.0",
        name="whiplash-c2",
        root_dir=None,
        dl_source=None,
    ):
        super().__init__(
            name,
            dl_source=dl_source,
            root_dir=root_dir,
            space=space,
            resample=resample,
            prep=prep,
            fp_version=fp_version,
        )
        self.tasks = ["whiplash"]

    def rename_func(self, sid, task, run, suffix=".npy"):
        if task == "whiplash":
            assert run in [1, 2]
            if suffix == ".npy":
                basename = f"sub-{sid}_ses-{run+1}_task-movie_run-02" + suffix
            else:
                basename = f"sub-{sid}_ses-{run+1}_task-movie_run-02" + suffix
        else:
            raise ValueError(f"Task {task} not recognized.")
        return basename


class WhiplashC3(Dataset):
    def __init__(
        self,
        space=["onavg-ico32", "mni-4mm"],
        resample=["1step_pial_overlap", "1step_linear_overlap"],
        prep="default",
        fp_version="23.2.0",
        name="whiplash-c3",
        root_dir=None,
        dl_source=None,
    ):
        super().__init__(
            name,
            dl_source=dl_source,
            root_dir=root_dir,
            space=space,
            resample=resample,
            prep=prep,
            fp_version=fp_version,
        )
        self.tasks = ["whiplash", "localizer"]

    def rename_func(self, sid, task, run, suffix=".npy"):
        if task == "whiplash":
            assert run == 1
            basename = f"sub-{sid}_task-video_run-01" + suffix
        elif task == "localizer":
            basename = f"sub-{sid}_task-localizer_run-01" + suffix
        else:
            raise ValueError(f"Task {task} not recognized.")
        return basename


class IBC(Dataset):
    def __init__(
        self,
        space=["onavg-ico32", "mni-4mm"],
        resample=["1step_pial_overlap", "1step_linear_overlap"],
        prep="default",
        fp_version="23.2.0",
        name="IBC",
        root_dir=None,
        dl_source=None,
    ):
        super().__init__(
            name,
            dl_source=dl_source,
            root_dir=root_dir,
            space=space,
            resample=resample,
            prep=prep,
            fp_version=fp_version,
        )
        self.tasks = ["raiders", "tgbu"]


class GoodBadUgly(Dataset):
    """The Good, the Bad, and the Ugly dataset.

    This dataset contains fMRI responses while participants passively viewed
    the Italian version of the movie *The Good, the Bad, and the Ugly*. The
    3 clips used in the fMRI scan was 10 minutes each (30 minutes in total,
    from 16 min 48 s to 46 min 48 s), with viewing angles of 24 x 10.2 visual
    degrees.

    Accordingly, each run was 10 minutes long (300 volumes, TR = 2 s). The
    voxel size was 2.875 mm x 2.875 mm x 3.5 mm, with a 80 x 80 in-plane
    matrix and 32 slices. The coverage was 230 mm x 230 mm x 112 mm.

    Of the 23 participants, 22 had complete data (3 runs) and 1 participant
    had only 2 runs. The NIFTI data was provided by Haiyan Wang and Wim
    Vanduffel.

    The data were used in Mantini et al. (2012, Nature Methods,
    https://doi.org/10.1038/nmeth.1868). Please contact Dr. Wim Vanduffel
    (https://www.kuleuven.be/wieiswie/en/person/00010250) if you are interested
    in using the data.
    """

    def __init__(
        self,
        space=["onavg-ico32", "mni-4mm"],
        resample=["1step_pial_overlap", "1step_linear_overlap"],
        prep="default",
        fp_version="20.2.7",
        name="GoodBadUgly",
        root_dir=None,
        dl_source=None,
    ):
        super().__init__(
            name,
            dl_source=dl_source,
            root_dir=root_dir,
            space=space,
            resample=resample,
            prep=prep,
            fp_version=fp_version,
        )
        self.tasks = ["goodbadugly"]

class HBN(Dataset):
    def __init__(
        self,
        space=["onavg-ico32", "mni-2mm"],
        resample=["1step_pial_overlap", "1step_fmriprep_overlap"],
        prep="default",
        fp_version="sub*",
        name="HBN",
        root_dir= "/dartfs/rc/lab/D/DBIC/DBIC/archive/HBN/nipoppy_HBN/derivatives/nb_prep/0.1.0/output", #"/dartfs/rc/lab/D/DBIC/DBIC/archive/HBN/nb-data/HBN",
        dl_source=None,
    ):
        super().__init__(
                name,
                dl_source=dl_source,
                root_dir=root_dir,
                space=space,
                resample=resample,
                prep=prep,
                fp_version=fp_version,
            )
        self.tasks = ["rest", "movieDM", "movieTP","peer"]
    def rename_func(self, sid, task, run, suffix=".npy"):
        if task in ["movieDM", "movieTP"]:
            assert run==1, "movie tasks only have one run"
            basename=f"sub-{sid}*_task-{task}*{suffix}"
        else:
            basename=f"sub-{sid}*_task-{task}*run-{run:d}{suffix}"
        return basename

class HCD(Dataset):
    def __init__(
        self,
        space=["onavg-ico32"],
        resample=["msmsulc_uncleaned"],
        prep="default",
        fp_version="hcp-minimal-preprocessing",
        name="HCD",
        root_dir= "/dartfs/rc/lab/H/HaxbyLab/datasets/HCPD/nb-data/", #"/dartfs/rc/lab/D/DBIC/DBIC/archive/HBN/nb-data/HBN",
        dl_source=None,
    ):
        super().__init__(
                name,
                dl_source=dl_source,
                root_dir=root_dir,
                space=space,
                resample=resample,
                prep=prep,
                fp_version=fp_version,
            )
        self.tasks = ["rest1", "rest2", "guessing","carit", "emotion"]

    def load_confounds(self, sid, task, run, fp_version=None):
        if fp_version is None:
            fp_version = self.fp_version
        suffix_li = [
            "desc-confounds_timeseries.npy",
            "desc-confounds_timeseries.tsv",
        ]
        output = []
        for suffix in suffix_li:
            if self.rename_func is not None:
                fn = [
                    fp_version,
                    "confounds",
                    self.rename_func(sid, task, run, "_" + suffix),
                ]
            elif self.renaming is None:
                fn = [
                    fp_version,
                    "confounds",
                    f"sub-{sid}_task-{task}_run-{run:02d}_{suffix}",
                ]
            else:
                fn = [
                    fp_version,
                    "renamed_confounds",
                    f"sub-{sid}_task-{task}_run-{run:02d}_{suffix}",
                ]
                fn = self.renaming["/".join(fn)].split("/")
            o = self.dl_dset.get(fn, on_missing="raise")
            output.append(o)
        output.append(None)  # no mask-timeseries file for HCD
        return output

    def rename_func(self, sid, task, run, suffix=".npy"):
        if isinstance(run,str):
            basename = f"sub-{sid}_ses-V1_task-{task}_run-{run}{suffix}"
        else:
            basename = f"sub-{sid}_ses-V1_task-{task}_run-{run:02d}{suffix}"
        return basename

datasets = {
    "forrest": Forrest,
    "bologna": Bologna,
    "dalmatians": Dalmatians,
    "spacetop": SpaceTop,
    "camcan": CamCAN,
    "id1000": ID1000,
    "raiders": Raiders,
    "praiders": PhilipsRaiders,
    "budapest": Budapest,
    "monkeykingdom": MonkeyKingdom,
    "monkey-kingdom-eng": MonkeyKingdomEng,
    "life": Life,
    "hbn-ssi": HBNSSI,
    "whiplash-c1": WhiplashC1,
    "whiplash-c2": WhiplashC2,
    "whiplash-c3": WhiplashC3,
    "ibc": IBC,
    "goodbadugly": GoodBadUgly,
    "hca": HCA,
    "monkey-action": MonkeyAction,
    "bellaria": Bellaria,
    "hcd": HCD,
    "hbn":HBN,
}

def get_dataset(name, **kwargs):
    if name not in datasets:
        raise ValueError(
            f"Dataset {name} not recognized. Valid datasets are: {datasets.keys()}"
        )
    return datasets[name](**kwargs)
