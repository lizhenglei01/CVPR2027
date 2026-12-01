from unittest.mock import patch

from config.settings import Config
from core.actor import VISION_SYSTEM
from core.loop import _vlm_look


def test_single_shot_visual_route_receives_all_supplied_views():
    datas = [b'view-1', b'view-2', b'view-3']
    seen = {}

    def prepare(images, **kwargs):
        seen['images'] = images
        return 'combined-view-image', 'three supplied views'

    def read(model, system, question, **kwargs):
        seen['system'] = system
        seen['question'] = question
        seen['image'] = kwargs['image']
        return 'visual count response'

    cfg = Config(vision_rounds=1, look_ensemble=1, vision_model='vision-test')
    with patch('core.eyes.prepare_look_images', side_effect=prepare), \
            patch('core.eyes.chat', side_effect=read):
        result = _vlm_look('vision-test', 'Count unique flowers across views.',
                           datas, None, cfg)

    assert result == 'visual count response'
    assert seen['images'] == datas
    assert seen['image'] == 'combined-view-image'
    assert seen['system'] == VISION_SYSTEM
    assert 'stable visual anchors' not in seen['system']
    assert seen['question'] == 'Count unique flowers across views.'
