"""Code copied from the Elliot localization evaluator. Do not edit or reformat.

Source commit: ``1f8deef7ad``.

The layout follows the source: ``kinds/`` (how each kind of question is asked,
read and scored), ``prompts/`` (how each prompt family is worded) and
``benchmarks/`` (one file per benchmark), with ``tasks.py`` putting them
together and ``run.py`` running inference.

Every file here is byte-identical to its source except for the substitutions
listed in ``SOURCES`` below: import lines, which make the copies import each
other as a package instead of relying on ``sys.path``, and the Rex-Omni path of
``baseline_vllm.py``, which no recipe uses. ``tests/test_elliot_localization.py``
undoes exactly those substitutions and checks the SHA-256 of the source file,
so any other change fails the tests. The directory is excluded from ruff in
``pyproject.toml`` for the same reason.

Rex-Omni's own evaluation code is copied verbatim from IDEA-Research/Rex-Omni at
``b4fc0644e048f4c3e33611b2caf1d56bd905d43a`` (the evaluator vendors the same
files unchanged): ``other_metric.py`` (``evaluation/metrics/``),
``coco_lvis_metric.py`` (``evaluation/metrics/``),
``convert_coco_lvis_to_standard_format.py`` (``evaluation/utils/``) and the
FastEvaluate C/C++ sources in ``fastevaluate/``
(``evaluation/fastevaluate/fastevaluate/``), which ``../fastevaluate.py``
builds on first use as Rex-Omni's ``setup.py`` does.

Rex-Omni code, those files and the Rex-Omni prompt templates in
``prompts/rex_omni.py``, is under the IDEA License 1.0 (``LICENSE-Rex-Omni``),
which permits non-commercial research use only. They start with its
attribution notice (``attribution`` below), which the tests check and strip
before comparing the file with its source. ``cJSON`` and ``maskApi`` in
``fastevaluate/`` also keep their own MIT and Simplified BSD notices.
"""

SOURCE_COMMIT = "b4fc0644e048f4c3e33611b2caf1d56bd905d43a"
REX_OMNI_REPO = "https://github.com/IDEA-Research/Rex-Omni"
REX_OMNI_COMMIT = "6508981c1e0c3fbb2dbe7b962a4bb745005f3e2e"
REX_OMNI_NOTICE = (
    "Rex-Omni is licensed under the IDEA License 1.0, "
    "Copyright (c) IDEA. All Rights Reserved."
)


REX_OMNI_FILES = {
    "other_metric.py": "evaluation/metrics/other_metric.py",
    "coco_lvis_metric.py": "evaluation/metrics/coco_lvis_metric.py",
    "convert_coco_lvis_to_standard_format.py": (
        "evaluation/utils/convert_coco_lvis_to_standard_format.py"
    ),
    **{
        f"fastevaluate/{name}": f"evaluation/fastevaluate/fastevaluate/{name}"
        for name in (
            "cJSON.c",
            "cJSON.h",
            "cocoeval.cpp",
            "cocoeval.h",
            "fastevaluate.cpp",
            "maskApi.c",
            "maskApi.h",
        )
    },
}


def attribution(name: str) -> str:
    """The header a vendored file starts with ("" for the evaluator's own files)."""
    if name in REX_OMNI_FILES:
        lines = [
            f"Copied from {REX_OMNI_REPO}",
            f"at {REX_OMNI_COMMIT},",
            f"{REX_OMNI_FILES[name]}.",
            REX_OMNI_NOTICE,
            "Non-commercial research use only; see LICENSE-Rex-Omni in the _vendor directory.",
        ]
    elif name == "prompts/rex_omni.py":
        lines = [
            "The Rex-Omni prompt templates in this file come from",
            f"{REX_OMNI_REPO}.",
            REX_OMNI_NOTICE,
            "Non-commercial research use only; see LICENSE-Rex-Omni in the _vendor directory.",
        ]
    else:
        return ""
    comment = "//" if name.endswith((".c", ".cpp", ".h")) else "#"
    return "\n".join(f"{comment} {line}" for line in lines) + "\n\n"


# vendored file -> (path in the source repo, source SHA-256, [(original, replacement)])
SOURCES = {'tasks.py': ('evals_localization/tasks.py',
              'de23214ef70ba7abd62eb45fa666432a0b7965d8e6028b384ac788819f800933',
              [('import benchmarks\n', 'from . import benchmarks\n'),
               ('import kinds\n', 'from . import kinds\n'),
               ('import output_formats\n', 'from . import output_formats\n'),
               ('import prompts\n', 'from . import prompts\n'),
               ('from prompts import FAMILIES\n', 'from .prompts import FAMILIES\n'),
               ('from prompts.elliot_loc import MIXED_SPECIAL_XYXY_GROUPED, NATIVE_XYXY_GROUPED\n',
                'from .prompts.elliot_loc import MIXED_SPECIAL_XYXY_GROUPED, '
                'NATIVE_XYXY_GROUPED\n'),
               ('from task_types import TaskType\n', 'from .task_types import TaskType\n')]),
 'task_types.py': ('evals_localization/task_types.py',
                   '7dc65f5e307d9e4947f88d2f17c58c06196dac01ea42bc15e0972a3c28bdeb9c',
                   []),
 'output_formats.py': ('evals_localization/output_formats.py',
                       '635cb1ee7058ff649c288dc4f59aa835e64ac5abe4f3eb52f54b7dc5e6540228',
                       []),
 'localization_parsing.py': ('evals_localization/localization_parsing.py',
                             'bc5887d38e87662afd436466ac9e1aad0beb939720863179d26e6846938a895d',
                             [('import benchmarks\n', 'from . import benchmarks\n'),
                              ('import prompts\n', 'from . import prompts\n'),
                              ('import tasks as T\n', 'from . import tasks as T\n')]),
 'scorers.py': ('evals_localization/scorers.py',
                '216f4ad26e1cca448436fd0bf7887e6d22d76e7281aefa284f5ffd3f8704e770',
                [('    from kinds import referring\n', '    from .kinds import referring\n'),
                 ('    from kinds import gui\n', '    from .kinds import gui\n')]),
 'other_metric.py': ('evals_localization/vendor/rex_omni/metrics/other_metric.py',
                     'da1474743b6c7c090b7a68eeaddb5b988952273c7cdc1790a6f5bf0fa0877dbb',
                     []),
 'run.py': ('evaluator/run.py',
            'ed18f39d7047e1bfdc586de3c879e6b3a7d20628bb6a141fb37688f126dbeef6',
            [('    eval_root = Path(__file__).resolve().parents[1] / "evals_localization"\n'
              '    if str(eval_root) not in sys.path:\n'
              '        sys.path.insert(0, str(eval_root))\n'
              '    import tasks\n',
              '    from . import tasks\n'),
             ('    "baseline_vllm": "adapters.baselines.baseline_vllm",\n',
              '    "baseline_vllm": "oellm.contrib.elliot_localization._vendor.baseline_vllm",\n'
              '    "elliot_vllm": '
              '"oellm.contrib.elliot_localization._vendor.elliot_vllm_adapter",\n')]),
 'baseline_vllm.py': ('evaluator/adapters/baselines/baseline_vllm.py',
                      'f04e75459d44c173538994e141dc860c98459d28fd48553aa06548979ba04179',
                      [('"""Stock vLLM Qwen3.5 and Rex-Omni, using the existing benchmark '
                        'parsers."""\n',
                        '"""Stock vLLM Qwen3.5, using the existing benchmark parsers."""\n'),
                       ('import sys\nfrom pathlib import Path\n\nfrom PIL import Image\n',
                        'from PIL import Image\n'),
                       ('    root = Path(__file__).resolve().parents[3] / "evals_localization"\n'
                        '    sys.path.insert(0, str(root))\n'
                        '    from localization_parsing import _parse\n',
                        '    from .localization_parsing import _parse\n'),
                       ('    if family not in ("qwen", "rex-omni"):\n'
                        '        raise ValueError(f"Unsupported stock baseline: {family}")\n',
                        '    if family != "qwen":\n'
                        '        raise ValueError(f"Unsupported stock baseline: {family}")\n'),
                       ('    processor = AutoProcessor.from_pretrained(processor_path, '
                        '**processor_kwargs)\n'
                        '    if family == "rex-omni":\n'
                        '        sys.path.insert(0, str(root / "vendor/rex_omni"))\n'
                        '        from inference_text_prompt import DEFAULT_PROMPT, '
                        'parse_prediction\n'
                        "        # Fail before allocating GPUs if Transformers has shifted Rex's "
                        'IDs.\n'
                        '        for token, expected in (("<0>", 150643), ("<999>", 151642), '
                        '("<|im_end|>", 151645)):\n'
                        '            actual = processor.tokenizer.convert_tokens_to_ids(token)\n'
                        '            if actual != expected:\n'
                        '                raise ValueError(f"Rex tokenizer: {token}={actual}, '
                        'expected {expected}")\n',
                        '    processor = AutoProcessor.from_pretrained(processor_path, '
                        '**processor_kwargs)\n'),
                       ('                if family == "rex-omni":\n'
                        '                    messages.insert(0, {"role": "system", "content": '
                        'DEFAULT_PROMPT})\n'
                        '                text = processor',
                        '                text = processor'),
                       ('                if family == "rex-omni":\n'
                        '                    predictions = parse_prediction(raw, image.width, '
                        'image.height,\n'
                        '                                                   image.height, '
                        'image.width, "xyxy",\n'
                        '                                                   '
                        'record.get("task_name"))\n'
                        '                else:\n'
                        '                    predictions = _parse(raw.split("</think>")[-1], '
                        'record, family,\n'
                        '                                         image.width, image.height)\n',
                        '                predictions = _parse(raw.split("</think>")[-1], record, '
                        'family,\n'
                        '                                     image.width, image.height)\n')]),
 'elliot_vllm_adapter.py': ('evaluator/adapters/elliot_vllm.py',
                            '6ad84007e86303dd7c793704be54bd29f1decbf2acc012bfbede1a2b76549a39',
                            [('from decoders.discrete_ntp import decode\n',
                              'from .decoders.discrete_ntp import decode\n'),
                             ('        from localization_parsing import _parse\n',
                              '        from .localization_parsing import _parse\n'),
                             ('        from decoders.mixed_special import decode as decoder\n',
                              '        from .decoders.mixed_special import decode as decoder\n')]),
 'decoders/__init__.py': ('evaluator/decoders/__init__.py',
                          '04e17e956be526073c3f414d816f313cd26967a67681361384ee77b9ec6170bf',
                          []),
 'decoders/discrete_ntp.py': ('evaluator/decoders/discrete_ntp.py',
                              '15494b078cec7571d796b92123058890cd00a30671921bfd7d7dca3bfef0b554',
                              []),
 'decoders/mixed_special.py': ('evaluator/decoders/mixed_special.py',
                               'd57cfd2cf91fff69f837d7eb38bb5c766bd47b69eff569875fe0eab5cf84543a',
                               [('from decoders.discrete_ntp import absolute_box, absolute_point\n',
                                 'from ..decoders.discrete_ntp import absolute_box, '
                                 'absolute_point\n')]),
 'elliot_vllm_plugin/pyproject.toml': ('integrations/elliot_vllm/pyproject.toml',
                                       '421677e6e4a927d7310d18b9e8530d52754040a4c510a48bd09a86e9890ebaa9',
                                       []),
 'elliot_vllm_plugin/elliot_vllm/__init__.py': ('integrations/elliot_vllm/elliot_vllm/__init__.py',
                                                '3ef07045a0634b56c3816ddf6dacb9d11ad000bf082332d22a73beae5c53411d',
                                                []),
 'elliot_vllm_plugin/elliot_vllm/model.py': ('integrations/elliot_vllm/elliot_vllm/model.py',
                                             '59ac4b765fd6cef7b17eba07d9ffbee8d8a2c403db57c04255db13c7dfa6df36',
                                             []),
 'elliot_vllm_plugin/elliot_vllm/processing.py': ('integrations/elliot_vllm/elliot_vllm/processing.py',
                                                  '8beb59ac57cc8208c10473c5ce38aaa046358eedb08eed2dd9d8ae1f975aaf4e',
                                                  []),
 'elliot_vllm_plugin/elliot_vllm/sampling.py': ('integrations/elliot_vllm/elliot_vllm/sampling.py',
                                                '17af3f2d6f73cb660951a6af3f37ceca0e84f86e2e9feb3505659f52f2acb23d',
                                                []),
 'elliot_vllm_plugin/elliot_vllm/vision_attention.py': ('integrations/elliot_vllm/elliot_vllm/vision_attention.py',
                                                        '992ebb8b3aeeb0b948f431ff7ef719fcf095db6a96950d1ba906cf150b63050b',
                                                        []),
 'prompts/__init__.py': ('evals_localization/prompts/__init__.py',
                         '7e9ff5b9b797d131bd6712886490985157892ee775b4bb9086c424853fe2a06a',
                         []),
 'prompts/_shared.py': ('evals_localization/prompts/_shared.py',
                        '8ace998199f86cb595c0d7a2ffa213483a8fe04668ef76607f6fff7ff4eb1473',
                        []),
 'prompts/elliot.py': ('evals_localization/prompts/elliot.py',
                       '9a89f6053da127d3d1eeecb102df38d5a2c0970076606736fd5f1ec2eeb527e3',
                       [('from task_types import TaskType\n',
                         'from ..task_types import TaskType\n')]),
 'prompts/elliot_loc.py': ('evals_localization/prompts/elliot_loc.py',
                           '059d5886ca267362b4a180b1a42495b61be69be4e74af8b033d51d2fda6c6feb',
                           [('    import localization_parsing as P\n',
                             '    from .. import localization_parsing as P\n'),
                            ('from task_types import TaskType\n',
                             'from ..task_types import TaskType\n')]),
 'prompts/qwen.py': ('evals_localization/prompts/qwen.py',
                     'a3b26442e7977cd22286b45e1eccb6fc41c8dfe7f5b9497fb50121ba9fb04768',
                     [('from task_types import TaskType\n',
                       'from ..task_types import TaskType\n')]),
 'prompts/rex_omni.py': ('evals_localization/prompts/rex_omni.py',
                         'b3e7c34c6f47fb13e431027a8bdf50425168b2db258bd10a8d21a57cdf75bf75',
                         [('from task_types import TaskType\n',
                           'from ..task_types import TaskType\n')]),
 'kinds/__init__.py': ('evals_localization/kinds/__init__.py',
                       'ef79effb057776b9a38c5e7059f5fb66a9b114ee77fc519a56a619bff03c4d7d',
                       []),
 'kinds/detection.py': ('evals_localization/kinds/detection.py',
                        'd6b537f0a13ae394328d7158967ffb5b901cc9ea4640d55cbc97e2782b510882',
                        [('import localization_parsing as P\n',
                          'from .. import localization_parsing as P\n'),
                         ('import prompts\n', 'from .. import prompts\n'),
                         ('from task_types import TaskType\n',
                          'from ..task_types import TaskType\n')]),
 'kinds/gui.py': ('evals_localization/kinds/gui.py',
                  'c8afd9d958b9cd3845ac420d1aef366c8e2178b7ba6466c379d2f799a6406d03',
                  [('import localization_parsing as P\n',
                    'from .. import localization_parsing as P\n'),
                   ('import prompts\n', 'from .. import prompts\n'),
                   ('from task_types import TaskType\n', 'from ..task_types import TaskType\n')]),
 'kinds/keypoint.py': ('evals_localization/kinds/keypoint.py',
                       'bd4428640df13c42a7164cee73b00513024994a3b3aae2c8b2a600b87f04c111',
                       [('import localization_parsing as P\n',
                         'from .. import localization_parsing as P\n'),
                        ('import prompts\n', 'from .. import prompts\n'),
                        ('from task_types import TaskType\n',
                         'from ..task_types import TaskType\n')]),
 'kinds/ocr.py': ('evals_localization/kinds/ocr.py',
                  'efe1d9cacd67a73ebccb4d616155e653c079dcb4cc3c950a0cc679533bbf44d4',
                  [('import localization_parsing as P\n',
                    'from .. import localization_parsing as P\n'),
                   ('import prompts\n', 'from .. import prompts\n'),
                   ('from task_types import TaskType\n', 'from ..task_types import TaskType\n')]),
 'kinds/pointing.py': ('evals_localization/kinds/pointing.py',
                       '5276cfc0342b1ce4c48ae36794a41aa27210d2b2283a9865c8682e6f1d9c8b12',
                       [('import localization_parsing as P\n',
                         'from .. import localization_parsing as P\n'),
                        ('import prompts\n', 'from .. import prompts\n'),
                        ('from task_types import TaskType\n',
                         'from ..task_types import TaskType\n')]),
 'kinds/referring.py': ('evals_localization/kinds/referring.py',
                        '08a2c1ebd6ae99918a6acac09736768a0419ed8f1527b786b062a1dec1435cce',
                        [('import localization_parsing as P\n',
                          'from .. import localization_parsing as P\n'),
                         ('import prompts\n', 'from .. import prompts\n'),
                         ('from task_types import TaskType\n',
                          'from ..task_types import TaskType\n')]),
 'kinds/referring_people.py': ('evals_localization/kinds/referring_people.py',
                               '190677ab9bdbca2871b77d3ff517ff98ef70c8036e6e7dede3a5e555fbafcdd6',
                               [('import localization_parsing as P\n',
                                 'from .. import localization_parsing as P\n'),
                                ('import prompts\n', 'from .. import prompts\n'),
                                ('from task_types import TaskType\n',
                                 'from ..task_types import TaskType\n')]),
 'kinds/visual_prompting.py': ('evals_localization/kinds/visual_prompting.py',
                               '375262deb5d1c15bcc5c729890a8c25091e302d9a1823b2d0e19ed04561ceccf',
                               [('import localization_parsing as P\n',
                                 'from .. import localization_parsing as P\n'),
                                ('import prompts\n', 'from .. import prompts\n'),
                                ('from task_types import TaskType\n',
                                 'from ..task_types import TaskType\n')]),
 'benchmarks/__init__.py': ('evals_localization/benchmarks/__init__.py',
                            '1bcee104059efab6b080bb00abef462035ca1337e663dffeac42c6b8fffb8cd1',
                            []),
 'benchmarks/ap10k.py': ('evals_localization/benchmarks/ap10k.py',
                         'ec08cca3b2896de4440b0943cc0e910be4f160b0aae7fe18622396e2af523935',
                         [('from kinds import keypoint\n', 'from ..kinds import keypoint\n'),
                          ('from scorers import rex_f1\n', 'from ..scorers import rex_f1\n')]),
 'benchmarks/base.py': ('evals_localization/benchmarks/base.py',
                        '51584f868bbe783e204d6be97a4527f85bd9729318c9628b3332d86ad791bed1',
                        []),
 'benchmarks/coco.py': ('evals_localization/benchmarks/coco.py',
                        '70d59efb03b32433f1ca767a3a4e5d7414aa85cdddd9c39399b02c57b60800ee',
                        [('from kinds import detection, pointing\n',
                          'from ..kinds import detection, pointing\n'),
                         ('from scorers import official_ap, rex_f1\n',
                          'from ..scorers import official_ap, rex_f1\n')]),
 'benchmarks/dense200.py': ('evals_localization/benchmarks/dense200.py',
                            '90e8b4ed0a8b7d905bacdcddc141f05bb8b3e13574c9b1947bfcbe630d17da21',
                            [('from kinds import detection, pointing\n',
                              'from ..kinds import detection, pointing\n'),
                             ('from scorers import rex_f1\n', 'from ..scorers import rex_f1\n')]),
 'benchmarks/doclaynet.py': ('evals_localization/benchmarks/doclaynet.py',
                             '00f5cbb55179b75afe0b8c35b7e640623ea3069dee15504d05daac967fee26a3',
                             [('from kinds import detection\n', 'from ..kinds import detection\n'),
                              ('from scorers import rex_f1\n', 'from ..scorers import rex_f1\n')]),
 'benchmarks/fscd.py': ('evals_localization/benchmarks/fscd.py',
                        'bbba80b6062203fdeb18937cc76cd0c5ee010bf61e80d16f1e86a8a6254ffa26',
                        [('from kinds import visual_prompting\n',
                          'from ..kinds import visual_prompting\n'),
                         ('from scorers import rex_f1\n', 'from ..scorers import rex_f1\n')]),
 'benchmarks/hiertext.py': ('evals_localization/benchmarks/hiertext.py',
                            'b7065f600568f4564affc08b5166adb94437a430ca587ec81912a75ee118e4d2',
                            [('from kinds import ocr\n', 'from ..kinds import ocr\n'),
                             ('from scorers import rex_f1\n', 'from ..scorers import rex_f1\n')]),
 'benchmarks/humanref.py': ('evals_localization/benchmarks/humanref.py',
                            'a19be28784f577d1bdb4998fcdba76eb9bb305a98208b1e3cfc9b38c7cada1cb',
                            [('from kinds import pointing, referring_people\n',
                              'from ..kinds import pointing, referring_people\n'),
                             ('from scorers import rex_f1\n', 'from ..scorers import rex_f1\n')]),
 'benchmarks/ic15.py': ('evals_localization/benchmarks/ic15.py',
                        '515ac87fb09b8330874fcdc10b453470dcc11a7e614496a5fe4d885575da41fa',
                        [('from kinds import ocr\n', 'from ..kinds import ocr\n'),
                         ('from scorers import rex_f1\n', 'from ..scorers import rex_f1\n')]),
 'benchmarks/lvis.py': ('evals_localization/benchmarks/lvis.py',
                        '5fedfb0e7b2d70cc034f52f9c6ad5ce3f08efc90e723b80c987c4bda6d2a942e',
                        [('from kinds import detection, pointing\n',
                          'from ..kinds import detection, pointing\n'),
                         ('from scorers import official_ap, rex_f1\n',
                          'from ..scorers import official_ap, rex_f1\n')]),
 'benchmarks/m6doc.py': ('evals_localization/benchmarks/m6doc.py',
                         'e80ab1f3c5263760f18a744ed926987530e50a65c30b793e004237fc82c3ae25',
                         [('from kinds import detection\n', 'from ..kinds import detection\n'),
                          ('from scorers import rex_f1\n', 'from ..scorers import rex_f1\n')]),
 'benchmarks/odinw13.py': ('evals_localization/benchmarks/odinw13.py',
                           '661ff303950f8787e236e45424e86e8995967d05f42fad9fa87e4bc0744b2221',
                           [('from kinds import detection\n', 'from ..kinds import detection\n'),
                            ('from scorers import fixed_confidence_ap\n',
                             'from ..scorers import fixed_confidence_ap\n')]),
 'benchmarks/refcoco.py': ('evals_localization/benchmarks/refcoco.py',
                           '79f0f85d12e4bbbdf795edd0076c3d1be88cf6c1628092d8e9f1e62436b806f8',
                           [('from kinds import referring\n', 'from ..kinds import referring\n'),
                            ('from scorers import accuracy_at_iou05\n',
                             'from ..scorers import accuracy_at_iou05\n')]),
 'benchmarks/refcocog.py': ('evals_localization/benchmarks/refcocog.py',
                            '5d40615fcfb9d2493e4f95fa926f40bb2a7a649ac6600702f7a529bb4a8df58b',
                            [('from kinds import pointing, referring\n',
                              'from ..kinds import pointing, referring\n'),
                             ('from scorers import accuracy_at_iou05, rex_f1\n',
                              'from ..scorers import accuracy_at_iou05, rex_f1\n')]),
 'benchmarks/refspatial.py': ('evals_localization/benchmarks/refspatial.py',
                              '3e635a5728e0ee570dc31228e547b11c45ff19f9a024467e50df8475e56aabe4',
                              [('from kinds import pointing\n', 'from ..kinds import pointing\n'),
                               ('from prompts import FAMILIES\n',
                                'from ..prompts import FAMILIES\n'),
                               ('from scorers import mask_hit_accuracy\n',
                                'from ..scorers import mask_hit_accuracy\n')]),
 'benchmarks/screenspot_pro.py': ('evals_localization/benchmarks/screenspot_pro.py',
                                  '17c15cdd93b6e2731faed4750157f0a475c77b105409caf80bc65ad792650ce7',
                                  [('from kinds import gui\n', 'from ..kinds import gui\n'),
                                   ('from scorers import gui_hit_rate\n',
                                    'from ..scorers import gui_hit_rate\n')]),
 'benchmarks/screenspot_v2.py': ('evals_localization/benchmarks/screenspot_v2.py',
                                 '97e27a069abb07e63e9ebce396308dcf03bf6851e46bd8493ac174b2097587ea',
                                 [('from kinds import gui\n', 'from ..kinds import gui\n'),
                                  ('from scorers import gui_hit_rate\n',
                                   'from ..scorers import gui_hit_rate\n')]),
 'benchmarks/sroie.py': ('evals_localization/benchmarks/sroie.py',
                         '6b8a52233e3c658e0de7b1d5829b51250c5b337020a8b50632f646d026418079',
                         [('from kinds import ocr\n', 'from ..kinds import ocr\n'),
                          ('from scorers import rex_f1\n', 'from ..scorers import rex_f1\n')]),
 'benchmarks/totaltext.py': ('evals_localization/benchmarks/totaltext.py',
                             'cc4bb2e58f49c0b8998592f0bf8d4ac9b007b0fbbd34526bc7e6fbbd5d0bf3fa',
                             [('from kinds import ocr\n', 'from ..kinds import ocr\n'),
                              ('from scorers import rex_f1\n', 'from ..scorers import rex_f1\n')]),
 'benchmarks/visdrone.py': ('evals_localization/benchmarks/visdrone.py',
                            'a96bcbac9af3bec4b8e945119653dcec4d1c7b4802ce0668f742ce7dd77121df',
                            [('from kinds import detection, pointing\n',
                              'from ..kinds import detection, pointing\n'),
                             ('from scorers import rex_f1\n', 'from ..scorers import rex_f1\n')]),
 'coco_lvis_metric.py': ('evals_localization/vendor/rex_omni/metrics/coco_lvis_metric.py',
                         'ea77f5bf3c950d3933c7aca891c76229743936a7e931673afdbba581d5176a7e',
                         [('import fastevaluate as fe\n',
                           'from ..fastevaluate import fastevaluate as fe\n')]),
 'convert_coco_lvis_to_standard_format.py': ('evals_localization/vendor/rex_omni/utils/convert_coco_lvis_to_standard_format.py',
                                             '5f5e5b58bbca0981c7bb202d35efbb4376761ce1c403070723d524caa076b689',
                                             []),
 'fastevaluate/cJSON.c': ('evals_localization/vendor/fastevaluate/fastevaluate/cJSON.c',
                          'de63e951ce3bc9b6938c7635575a6c90c3b364595b0b0f4c5ae8f9c83a43c17d',
                          []),
 'fastevaluate/cJSON.h': ('evals_localization/vendor/fastevaluate/fastevaluate/cJSON.h',
                          'c01a8ca5609bb2c956dd1ae836d5d926ec68153ecebc5a75ea0febc2e076da8d',
                          []),
 'fastevaluate/cocoeval.cpp': ('evals_localization/vendor/fastevaluate/fastevaluate/cocoeval.cpp',
                               'fc271896d2278ee01c56618d0999575e044d822208eed0cdbbf00767fadaf363',
                               []),
 'fastevaluate/cocoeval.h': ('evals_localization/vendor/fastevaluate/fastevaluate/cocoeval.h',
                             '53811406c06bfa907f1aec59756a7f5349bc959886f96401ff1e256eb479b93b',
                             []),
 'fastevaluate/fastevaluate.cpp': ('evals_localization/vendor/fastevaluate/fastevaluate/fastevaluate.cpp',
                                   'ba6aa248de057c03a5d3f63fbfbc97ec2a73bb6b6f4f4180831b842b7a88dc5f',
                                   []),
 'fastevaluate/maskApi.c': ('evals_localization/vendor/fastevaluate/fastevaluate/maskApi.c',
                            '758ceb636eb5700cc6ce39adfeca7359a492539b3124c44801d5e1fb4ea31964',
                            []),
 'fastevaluate/maskApi.h': ('evals_localization/vendor/fastevaluate/fastevaluate/maskApi.h',
                            'e4ac18f235054532c5040a143596a1dc5be090a801e9e0a1760b68dd59c4b36f',
                            [])}
