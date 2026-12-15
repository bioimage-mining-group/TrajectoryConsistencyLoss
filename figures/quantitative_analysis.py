"""
Figure quantitative multi-expériences (IoU violins + F1).

Organisation :
    2 lignes : segmentation et détection.
    3 colonnes : GOWT1, HeLa et U373.

À lancer à la racine du projet TrajectoryConsistencyLoss.
"""

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
import tifffile as tiff

from config import RESULTS_DIR, DATASETS
from src.evaluation import evaluate_segmentation


# ============================================================
# EXPERIENCES
# ============================================================

EXPERIMENTS = [
    dict(
        dataset='GOWT1',
        seq='02',
        label='Fluo-N2DH-GOWT1\n(Brownian motion)',
        motion='Brownian',
        shift=False,
        model='nuclei',
        pretrain=1,
        ours=21,
        temporal=3
    ),
    dict(
        dataset='Hela',
        seq='02',
        label='Fluo-N2DL-HeLa\n(Brownian motion)',
        motion='Brownian',
        shift=False,
        model='nuclei',
        pretrain=1,
        ours=7,
        temporal=3
    ),
    dict(
        dataset='PHC',
        seq='02',
        label='PhC-C2DH-U373\n(Directed motion)',
        motion='Directed',
        shift=False,
        model='cyto3',
        pretrain=1,
        ours=43,
        temporal=1
    ),
]


METHODS = {
    'pretrain': (
        'cellpose',
        'Cellpose3',
        'gray',
        'o'
    ),
    'temporal': (
        'cellpose_temporal_consistency',
        'Overlap-based TC',
        '#b2182b',
        '^'
    ),
    'ours': (
        'cellpose_finetune',
        'Trajectory-based TC',
        '#2166ac',
        's'
    ),
}


# ============================================================
# CONFIGURATION GRAPHIQUE
# ============================================================

THRESHOLD = .5

SAVE_FILE = Path(RESULTS_DIR) / 'metrics_article_all_2x3_independent_y.png'

FIG_WIDTH = 7.2
FIG_HEIGHT = 4.5

# Marges
LEFT_MARGIN = .13
RIGHT_MARGIN = .985
TOP_MARGIN = .90
BOTTOM_MARGIN = .16

# Espacements entre subplots
HSPACE = .65
WSPACE = .32

HEIGHT_RATIOS = [1.2, 1]

# Noms des datasets
DATASET_LABEL_FONTSIZE = 9

# Titres verticaux des lignes
ROW_LABEL_X = .025
ROW_LABEL_FONTSIZE = 9
ROW_LABEL_ROTATION = 90

ROW_LABELS = [
    'Segmentation performance',
    'Detection performance'
]

# Apparence des violins
VIOLIN_ALPHA = .15

# Limites des courbes F1
F1_XLIM = (.5, 1)

F1_XTICKS = [.5, .6, .7, .8, .9, 1]
# Limites et graduations indépendantes pour chaque dataset.
F1_Y_CONFIG = {
    'GOWT1': dict(ylim=(.80, .95), yticks=[.80, .85, .90, .95]),
    'Hela': dict(ylim=(.70, .95), yticks=[.70, .75, .80, .85, .90, .95]),
    'PHC': dict(ylim=(.40, 1.0), yticks=[.40, .50, .60, .70, .80, .90, 1.0]),
}

SHOW_FIGURE = False


plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 8,
    'axes.titlesize': 8,
    'axes.labelsize': 8,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 8,
    'legend.frameon': False,
    'axes.linewidth': .8,
    'xtick.major.size': 3,
    'ytick.major.size': 3,
})


# ============================================================
# CHARGEMENT DES EXPERIENCES
# ============================================================

def load_experiment(exp):

    dataset = exp['dataset']
    seq = exp['seq']

    test_dataset = f'{dataset}_{seq}'

    diam = (
        '17.0'
        if exp['model'] == 'nuclei'
        else '30.0'
    )

    suffix = '_shift' if exp['shift'] else ''

    # --------------------------------------------------------
    # Ground truth
    # --------------------------------------------------------

    gt_path = (
        Path(DATASETS[dataset][seq])
        / f'cellpose_preprocessed_{diam}{suffix}'
        / 'gt_instances'
        / 'label_tot.tif'
    )

    gt = tiff.imread(gt_path)

    per_cell = {}
    metrics = {}

    # --------------------------------------------------------
    # Evaluation des différentes méthodes
    # --------------------------------------------------------

    for key, (folder, label, color, marker) in METHODS.items():

        run = (
            Path(RESULTS_DIR)
            / dataset
            / folder
            / f'{exp[key]:03d}'
        )

        pred_path = (
            run
            / test_dataset
            / 'instance_segmentation.tif'
        )

        pred = tiff.imread(pred_path)

        if pred.shape != gt.shape:
            raise ValueError(
                f'{run}: prediction {pred.shape} '
                f'!= GT {gt.shape}'
            )

        per_cell[key] = evaluate_segmentation(
            pred,
            gt,
            return_per_cell=True
        )['per_cell']

        # ----------------------------------------------------
        # Métriques F1
        # ----------------------------------------------------

        config = json.loads(
            (run / 'config.json').read_text()
        )

        metrics[key] = (
            config
            .get(test_dataset, {})
            .get('all', {})
        )

        if not {
            'thresholds',
            'F1 thresholds'
        } <= metrics[key].keys():

            raise ValueError(
                f'F1 metrics missing: {run}, {test_dataset}'
            )

    # --------------------------------------------------------
    # Association des mêmes cellules GT
    # --------------------------------------------------------

    keys = sorted(
        per_cell['pretrain'],
        key=per_cell['pretrain'].get
    )

    if not keys:
        raise ValueError(
            f'No evaluated GT cells: {test_dataset}'
        )

    values = {
        key: np.array([
            cells.get(k, 0.)
            for k in keys
        ])
        for key, cells in per_cell.items()
    }

    return dict(
        exp=exp,
        values=values,
        metrics=metrics
    )


# ============================================================
# FIGURE QUANTITATIVE
# ============================================================

def plot_all(
    results,
    save_file=SAVE_FILE,
    threshold=THRESHOLD
):

    n = len(results)

    if not n:
        raise ValueError('No experiments')

    # --------------------------------------------------------
    # Figure : 2 lignes × 3 colonnes
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        2,
        n,
        figsize=(FIG_WIDTH, FIG_HEIGHT),
        gridspec_kw={
            'height_ratios': HEIGHT_RATIOS
        },
        squeeze=False,
        sharey=False
    )

    # Partage de l'axe Y uniquement pour les violons.
    for ax in axes[0, 1:]:
        ax.sharey(axes[0, 0])

    fig.subplots_adjust(
        left=LEFT_MARGIN,
        right=RIGHT_MARGIN,
        top=TOP_MARGIN,
        bottom=BOTTOM_MARGIN,
        hspace=HSPACE,
        wspace=WSPACE
    )

    x = np.arange(3)
    width = .78 / len(METHODS)

    # ========================================================
    # UNE COLONNE PAR DATASET
    # ========================================================

    for i, result in enumerate(results):

        a = axes[0, i]
        b = axes[1, i]

        exp = result['exp']
        values = result['values']
        metrics = result['metrics']

        pre = values['pretrain']

        # ----------------------------------------------------
        # Catégories de cellules
        # ----------------------------------------------------

        groups = [
            np.ones(len(pre), dtype=bool),
            pre < threshold,
            pre >= threshold
        ]

        # ====================================================
        # VIOLIN PLOTS
        # ====================================================

        for k, (key, (_, label, color, marker)) in enumerate(
            METHODS.items()
        ):

            positions = (
                x
                + (k - (len(METHODS) - 1) / 2) * width
            )

            for pos, mask in zip(positions, groups):

                v = values[key][mask]

                if not len(v):
                    continue

                # --------------------------------------------
                # Distribution
                # --------------------------------------------

                if len(v) > 1 and np.ptp(v) > 1e-12:

                    parts = a.violinplot(
                        v,
                        positions=[pos],
                        widths=.9 * width,
                        showmeans=False,
                        showmedians=False,
                        showextrema=False,
                        points=150
                    )

                    for body in parts['bodies']:

                        body.set_alpha(None)

                        body.set_facecolor(
                            to_rgba(color, VIOLIN_ALPHA)
                        )

                        body.set_edgecolor(
                            to_rgba(color, 1)
                        )

                        body.set_linewidth(.8)

                # --------------------------------------------
                # Moyenne
                # --------------------------------------------

                a.hlines(
                    v.mean(),
                    pos - .32 * width,
                    pos + .32 * width,
                    color='black',
                    lw=1.2,
                    zorder=4
                )

            # =================================================
            # COURBES F1
            # =================================================

            b.plot(
                metrics[key]['thresholds'],
                metrics[key]['F1 thresholds'],
                color=color,
                marker=marker,
                markersize=3,
                linewidth=1.2
            )

        # ====================================================
        # AXES DES VIOLIN PLOTS
        # ====================================================

        a.set(
            xlim=(-.48, 2.48),
            ylim=(-.025, 1.025),
            yticks=[0, .5, 1],
            xticks=x
        )

        a.set_xticklabels(
            [
                'All\ncells',
                'Poorly\nsegmented',
                'Well\nsegmented'
            ],
            fontsize=7
        )

        a.tick_params(
            axis='x',
            pad=4
        )

        # ----------------------------------------------------
        # Effectifs sous les catégories
        # ----------------------------------------------------

        for j, mask in enumerate(groups):

            a.text(
                j,
                -.25,
                f'$n={mask.sum()}$',
                transform=a.get_xaxis_transform(),
                ha='center',
                va='top',
                fontsize=7,
                clip_on=False
            )

            if not mask.any():

                a.text(
                    j,
                    .5,
                    'N/A',
                    ha='center',
                    fontsize=7
                )

        # ====================================================
        # AXES DES COURBES F1
        # ====================================================

        y_config = F1_Y_CONFIG[exp['dataset']]
        b.set(
            xlim=F1_XLIM,
            xticks=F1_XTICKS,
            yticks=y_config['yticks']
        )
        # Appliquer les limites après les ticks pour éviter leur extension.
        b.set_ylim(*y_config['ylim'])
        b.tick_params(axis='y', labelleft=True)

        b.set_xticklabels([
            '0.5',
            '0.6',
            '0.7',
            '0.8',
            '0.9',
            '1'
        ])

        b.set_xlabel(
            r'IoU threshold $\tau_{\mathrm{IoU}}$'
        )

        # ====================================================
        # NOM DU DATASET
        # ====================================================

        a.set_title(
            exp['label'],
            fontsize=DATASET_LABEL_FONTSIZE,
            fontweight='normal',
            pad=10
        )

        # ====================================================
        # LABELS Y
        # ====================================================

        if i == 0:

            a.set_ylabel('Per-cell IoU')
            b.set_ylabel('F1 score')

        else:

            a.tick_params(
                axis='y',
                labelleft=True,
            )


    # ========================================================
    # TITRES VERTICAUX DES DEUX LIGNES
    # ========================================================

    for i, label in enumerate(ROW_LABELS):

        pos = axes[i, 0].get_position()

        fig.text(
            ROW_LABEL_X,
            (pos.y0 + pos.y1) / 2,
            label,
            ha='center',
            va='center',
            rotation=ROW_LABEL_ROTATION,
            fontsize=ROW_LABEL_FONTSIZE,
            fontweight='normal'
        )

    # ========================================================
    # LEGENDE COMMUNE
    # ========================================================

    handles = [
        Line2D(
            [0],
            [0],
            color=color,
            marker=marker,
            lw=1.2,
            markersize=4,
            label=label
        )
        for _, label, color, marker in METHODS.values()
    ]

    fig.legend(
        handles=handles,
        loc='lower center',
        bbox_to_anchor=(.5, .015),
        ncol=3,
        frameon=False
    )

    # ========================================================
    # SAUVEGARDE
    # ========================================================

    save_file = Path(save_file)

    save_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fig.savefig(save_file, dpi=300, facecolor='white')
    print(f'Saved: {save_file}')

    if SHOW_FIGURE:
        plt.show()

    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

if __name__ == '__main__':

    results = [
        load_experiment(exp)
        for exp in EXPERIMENTS
    ]

    plot_all(results)