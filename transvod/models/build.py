
from .transvod import TransVOD
from .transvod_pp import TransVODPP
from ..losses.matcher import HungarianMatcher
from ..losses.criterion import SetCriterion

def build_model_and_criterion(num_classes, num_queries=100, variant="transvod"):
    if variant.lower() in ["transvodpp", "transvod++", "pp"]:
        model = TransVODPP(num_classes=num_classes, num_queries=num_queries)
    else:
        model = TransVOD(num_classes=num_classes, num_queries=num_queries)
    matcher = HungarianMatcher(cost_class=2.0, cost_bbox=5.0, cost_giou=2.0, num_classes=num_classes+1)
    criterion = SetCriterion(matcher, weight_dict={'cls':2.0,'l1':5.0,'giou':2.0},
                             focal_alpha=0.25, focal_gamma=2.0)
    return model, criterion
