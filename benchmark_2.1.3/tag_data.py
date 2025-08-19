import re
import os
import json
import uuid

from pathlib import Path
from typing_extensions import Self
from concurrent.futures import ThreadPoolExecutor, as_completed
from torch import is_distributed

from tqdm import tqdm

from sptl.app.gpt.query_g4o import G4oManager

tag_net = {
  "CASE分析-辅助体系": {
    "scence": {
      "室内": "Indoor{Office|Kitchen|Bedroom|LivingRoom|Bathroom}",
      "户外": "Outdoor",
      "驾驶与交通": "Outdoor-DriveAndTraffic"
    },
    "dimension": {
      "2D(不涉及深度信息）": "2D",
      "3D（涉及深度信息）": "3D"
    },
    "modality": {
      "图片（单图）": "IMG(Si)",
      "图片（多图）": "IMG(Multi)",
      "视频": "Video"
    },
    "numeric": {
      "绝对数值": "Numeric(ABS)",
      "相对数值": "Numeric(REL)",
      "数值范围": "Range Estimation"
    },
    "relationship": {
      "相对关系": "Relative",
      "拓扑关系": "Topological",
      "因果关系": "Causal"
    },
    "tasks": {
      "物体识别": "Object Recognition",
      "文字识别": "Text Recognition",
      "空间理解与推理": "Spatial U&R",
      "意图推理": "Dynamic Reasoning",
      "未来预测": "Further Predict",
      "物体属性推理": "Object Attribute Reasoning{color|heading|shape|length|width|hight|distance}"
    }
  }
}

class BenchmarkTagger(object):

    def __init__(self, data_root, output_dir, qr_msg_dir, partten=None) -> None:
        if Path(data_root).is_dir():
            self.data_root = Path(data_root)
        else:
            self.data_root = Path(data_root).parent
            partten = str(Path(data_root).name)
        self.output_dir = Path(output_dir)
        self.qr_msg_dir = Path(qr_msg_dir)
        self.qr_msg_dir.mkdir(parents=True, exist_ok=True)
        self.partten = partten if partten else '*.jsonl'
        self.file2process = list()
        self.g4om = G4oManager()
        self.tixi = json.dumps(tag_net, ensure_ascii=False)
        self.pre_prompt = """我将提供一个 JSON 字典，其中描述了一个选择题或 QA 题的内容。
你的任务是判断该问题涉及到我提供的体系中的哪些标签。

具体要求如下：
1. **标签选择**：
   - 每个标签属于一个特定的分类（如 `scence`, `dimension`, `modality` 等）。
   - 标签体系的某些节点包含 `{}` 中的具体子项。在打标签时，你可以选择带上 `{}` 中的子项，也可以不带。
   - 如果 `{}` 中需要选择多项，请用 `|` 连接，例如`{color|distance}`。
   - 你可以在标签后添加方括号`[]`，在`[]`中附带不属于我提供的体系中的子项，你只有在这里可以写不属于我提供的评估体系的内容，其他内容必须和评估体系完全一致。

2. **标签一致性**：
   - 你返回的标签必须与我提供的体系中的叶子节点完全一致（方括号中的内容可选择性携带）。
   - 确保返回的标签结构符合体系要求。

以下是我提供的标签体系：
"""
        self.post_prompt = """请请以json格式返回，返回的示例如下:
```json
{
    "scence": ["indoor"],
    "dimension": ["2D"],
    "modality": ["IMG(Si)"],
    "numeric": ["Numeric(ABS)"],
    "tasks": ["Text Recognition", "Object Attribute Reasoning{color}"],
    "relationship": ["Topological[YOUR_TAG]"]
}
请阅读我提供的信息，并且作出答案：\n"""
        self.PROMPT = self.pre_prompt + self.tixi + self.post_prompt

    def _get_all_files(self):
        for _file in self.data_root.rglob(self.partten):
            self.file2process.append(_file)

    def process_single_item(self, item: dict):
        #import pdb; pdb.set_trace()
        question = item['question']
        choices = item.get('choices', [])
        answer = item.get('answer', [])
        basic_dct = {
            'question': question,
            'choices': choices,
            'answer': answer,
        }
        basic_str = json.dumps(basic_dct, ensure_ascii=False)
        query = self.PROMPT + basic_str
        attempt_times = 3
        while attempt_times > 0:
            try:
                response = self.g4om.chat_completion(query)
                attempt_times = -1
                qr_msg_file = self.qr_msg_dir / uuid.uuid4().hex
                with qr_msg_file.open('w') as f:
                    json.dump({'query': query, 'response': response}, f, indent=2, ensure_ascii=False)
                if response:
                    extraced_json = self.g4om.extract_rank_regex(response)
                    if 'info' not in item:
                        item['info'] = {}
                    item['info']['tag2.0'] = {
                        'no_image': extraced_json
                    }
            except:
                response = None
                attempt_times -= 1
                print(f'Fail to request {query}\n we will try {attempt_times} times more')
        return item

    def process_single_file(self, fp: Path):
        #import pdb; pdb.set_trace()
        new_data = ""
        with fp.open() as f:
            lines = f.readlines()
            data = [json.loads(line) for line in lines]
        for item in tqdm(data):
            new_item = self.process_single_item(item)
            new_data += json.dumps(new_item, ensure_ascii=False)
            new_data += '\n'
        relative_path = fp.relative_to(self.data_root)
        file2out = self.output_dir/relative_path
        file2out.parent.mkdir(parents=True, exist_ok=True)
        with open(self.output_dir/relative_path, 'w') as f:
            f.write(new_data)
        
    def process_single_file_mp(self, fp: Path):
        """
        多线程处理单个文件。
        """
        new_data = ""
        
        # 读取文件内容
        with fp.open() as f:
            lines = f.readlines()
            data = [json.loads(line) for line in lines]

        def process_item_wrapper(item):
            """
            包装单个数据处理逻辑，供线程池调用。
            """
            return json.dumps(self.process_single_item(item), ensure_ascii=False) + '\n'

        # 使用线程池处理数据
        with ThreadPoolExecutor(max_workers=5) as executor:
            results = list(tqdm(executor.map(process_item_wrapper, data), total=len(data)))

        # 拼接结果
        new_data = "".join(results)

        # 写入文件
        relative_path = fp.relative_to(self.data_root)
        file2out = self.output_dir / relative_path
        file2out.parent.mkdir(parents=True, exist_ok=True)
        with file2out.open('w') as f:
            f.write(new_data)

    def pipeline(self):
        self._get_all_files()
        for _file in self.file2process:
            # 这俩不需要都开
            #self.process_single_file(_file)
            self.process_single_file_mp(_file)


if __name__ == "__main__":
    indirs = [
        "/home/huyufeng/baidu/personal-code/spatial_synthesis/benchmarks/released/benchmark_2.1.0/data/common/magnifierbench_val.jsonl",
        "/home/huyufeng/baidu/personal-code/spatial_synthesis/benchmarks/released/benchmark_2.1.0/data/common/aokvqa_val.jsonl",
        "/home/huyufeng/baidu/personal-code/spatial_synthesis/benchmarks/released/benchmark_2.1.0/data/common/mathvista_val.jsonl",
        "/home/huyufeng/baidu/personal-code/spatial_synthesis/benchmarks/released/benchmark_2.1.0/data/common/vstar_val.jsonl",
        "/home/huyufeng/baidu/personal-code/spatial_synthesis/benchmarks/released/benchmark_2.1.0/data/common/mmvp_val.jsonl"
    ]
    for indir in indirs:
        #indir = '/home/huyufeng/baidu/personal-code/spatial_synthesis/benchmarks/released/benchmark_2.1.0/data/common/whatsup_val.jsonl'
        outdir = '/home/huyufeng/baidu/personal-code/spatial_synthesis/benchmarks/released/benchmark_2.1.2/data/common'
        qr_msg_dir = '/home/huyufeng/baidu/personal-code/spatial_synthesis/benchmarks/released/benchmark_2.1.2/qr_msg'
        bt = BenchmarkTagger(indir, outdir, qr_msg_dir)
        bt.pipeline()