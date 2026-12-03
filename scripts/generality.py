r"""Section 7: the same measurements on a second source (models trained on Mapillary Vistas).

The second-source run folders store their conditions under their own names (mapillary_c_clean, map_ref_val,
cityscapes_val, ...). configs/second_source maps the main configuration's role names to these files (file_of), so the
section 4-6 pipelines run unchanged and draw the same seeds as for the main models:

    CCU_CONFIG_DIR=configs/second_source python -m scripts.generality --signals <second-source runs dir> \
        --runs dlv3p_r50_mapillary_pretrained m2f_swin_l_mapillary_pretrained maskformer_r50_mapillary_pretrained \
        --out outputs/second_source

In the outputs, role names are kept: "mapillary_val" is Cityscapes and "cityscapes_c_*" is Mapillary-C.
Coverage levels: pass --alpha 0.05 or 0.2 to scripts/measure_coverage.py and scripts/repair.py.
"""
from src.pipelines.common import parallel
from src.pipelines.coverage import matched_coverage_loss
from src.pipelines.explain import class_mix_vs_confusion
from src.pipelines.repair import pixel_repair
from src.utils import cli, config


def main():
    a = cli.parser(__doc__).parse_args()
    P = config.paper()
    runs, out = cli.resolve(a, "generality")
    M, R = P["matching"], P["repair"]
    cli.save(parallel(matched_coverage_loss, [(r, P["alpha"], M["draws"], M["error_bin"], P["min_pixels_per_class"])
                                              for r in runs], a.workers), out, "matched_coverage")
    cli.save(parallel(class_mix_vs_confusion, [(r, P["bootstrap"]["draws"]) for r in runs], a.workers), out,
             "decomposition")
    cli.save(parallel(pixel_repair, [(r, P["alpha"], R["budgets"], R["draws"], [R["prior_weight"]],
                                      R["prior_weight_grid"], P["min_pixels_per_class"]) for r in runs], a.workers),
             out, "repair_pixel")


if __name__ == "__main__":
    main()
