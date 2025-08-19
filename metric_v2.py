import os
import json
import re
import argparse
import traceback

"""
    Support Data Example 1


    {
        "1": {
            "origin": {
                "instruction": "<image_0>What is the pose of the woman with yellow backpack?",
                "images": [
                    "https://bj.bcebos.com/v1/nlp-sr-share/data/benchmark/helm/vqa_choice/vstar_bench/direct_attributes/sa_33579.jpg"
                ],
                "options": [
                    "The pose of the woman with yellow backpack is squatting.",
                    "The pose of the woman with yellow backpack is standing.",
                    "The pose of the woman with yellow backpack is walking.",
                    "The pose of the woman with yellow backpack is running."
                ],
                "answer": "The pose of the woman with yellow backpack is squatting."
            },
            "question": "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n<image>\n<image_0>What is the pose of the woman with yellow backpack?You should choose the answer from following options: \nA. The pose of the woman with yellow backpack is squatting.\nB. The pose of the woman with yellow backpack is standing.\nC. The pose of the woman with yellow backpack is walking.\nD. The pose of the woman with yellow backpack is running.\nGive the selected option in bold on the first line, followed by an explanation starting from the second line.\n<|im_end|>\n<|im_start|>assistant\n",
            "text_outputs": [
                "C. The pose of the woman with yellow backpack is walking.\n\nThe woman with the yellow backpack is walking through the flower garden, as she is seen in motion and not in a stationary position. Her posture suggests that she is moving forward, likely enjoying the beautiful surroundings."
            ]
        }
    }

    Support Data Example 2

    {
        "14": {
            "origin": {
                "instruction": "We need your help to answer multiple-choice questions. Each question includes an image, a question, several choices, and a correct answer. Please note that the format for each question is uniform: image, question, choices, and answer.\n\nFirst, we will should you two example of our task.\n\nExample 1:\n<image>In which direction is the front wheel of the car on the right side facing?: \nA. Left\nB. Straight\nC. Right\n\nAnswer: \nC. Right\n\nExample 2:\n<image>How many bars are here?: \nA. There are two parallel bars in this photo.\nB. There are three bars in the photo. two are the same height and one is higher.\nC. There are two bars in this photo. one is high and one is low.\n\nAnswer: \nB. There are three bars in the photo. two are the same height and one is higher.\n\nNow, using the examples provided above as a guide, please answer the following question:\n\n<image>How many sticks of wood are in the image?: \nA. There are 6 sticks of wood.\nB. There are 3 sticks of wood.\nC. There is 1 stick of wood.\n\nAnswer: \n",
                "images": [
                    "/root/download/benchmark/Benchmark_1.0.5.1/local_images//realworldqa/0.webp",
                    "/root/download/benchmark/Benchmark_1.0.5.1/local_images//realworldqa/1.webp",
                    "/root/download/benchmark/Benchmark_1.0.5.1/local_images//realworldqa/21.webp"
                ],
                "options": "A. There are 6 sticks of wood.\nB. There are 3 sticks of wood.\nC. There is 1 stick of wood.\nPlease answer directly with only the letter of the correct option and nothing else.",
                "answer": "A",
                "id": "21_3b4c6ff2"
            },
            "question": "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nWe need your help to answer multiple-choice questions. Each question includes an image, a question, several choices, and a correct answer. Please note that the format for each question is uniform: image, question, choices, and answer.\n\nFirst, we will should you two example of our task.\n\nExample 1:\n<image>In which direction is the front wheel of the car on the right side facing?: \nA. Left\nB. Straight\nC. Right\n\nAnswer: \nC. Right\n\nExample 2:\n<image>How many bars are here?: \nA. There are two parallel bars in this photo.\nB. There are three bars in the photo. two are the same height and one is higher.\nC. There are two bars in this photo. one is high and one is low.\n\nAnswer: \nB. There are three bars in the photo. two are the same height and one is higher.\n\nNow, using the examples provided above as a guide, please answer the following question:\n\n<image>How many sticks of wood are in the image?: \nA. There are 6 sticks of wood.\nB. There are 3 sticks of wood.\nC. There is 1 stick of wood.\n\nAnswer: \n<|im_end|>\n<|im_start|>assistant\n",
            "text_outputs": [
                "A. There are 6 sticks of wood."
            ]
        }
    }

"""

def realworldqa_option_parser(options_str: str):
    _s = options_str.replace('Please answer directly with only the letter of the correct option and nothing else.', '')
    options = _s.split('\n')
    return options


def get_answer_option(origin_data):
    options = origin_data['options']
    answer = origin_data['answer']
    if not options:
        # 没有选项，是问答题
        return answer
    if isinstance(options, str):
        # 如果options不是列表，目前看到的answer都是直接写的A/B/C
        options = realworldqa_option_parser(options)
        # answer_index = ord(answer) - ord('A')
        return answer
    if answer not in options:
        return None
    index = options.index(answer)
    choose = chr(ord('A')+index)
    return choose

def word_to_digit(word):
    """
    将 0 到 10 的英文单词或数字字符串映射为阿拉伯数字，支持大小写，并移除末尾的标点符号和空格。
    
    参数:
    word (str): 英文单词或阿拉伯数字，可能包含末尾标点或空格
    
    返回:
    int 或 空字符串: 对应的阿拉伯数字 (0 到 10)，如果无法映射则返回空字符串
    """
    # 定义英文单词与阿拉伯数字的映射字典
    word_to_digit_map = {
        "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
        "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10
    }

    # 去除末尾的标点符号和空格
    word = word.strip()  # 去除两端的空格
    word = re.sub(r'[^\w\s]$', '', word)  # 去除末尾的标点符号

    # 将输入单词转换为小写
    word = word.lower()

    # 如果输入是阿拉伯数字的字符串，直接转换为整数
    if word.isdigit():
        num = int(word)
        return num if 0 <= num <= 10 else ""
    
    # 返回对应的数字，如果单词不在映射范围内，返回空字符串
    return word_to_digit_map.get(word, "")

def extract_bold_text_or_return_original(markdown_text):
    """
    提取 Markdown 文本中的粗体部分。如果没有粗体，返回原文。

    参数:
        markdown_text (str): Markdown 格式的字符串

    返回:
        list or str: 粗体文本列表或原文
    """
    if not markdown_text:
        return markdown_text
    # 匹配 **粗体** 或 __粗体__ 部分
    bold_texts = re.findall(r'\*\*(.*?)\*\*|__(.*?)__', markdown_text)
    
    # 如果找到粗体文本，返回提取的部分
    if bold_texts:
        return ' '.join([text[0] if text[0] else text[1] for text in bold_texts])
    
    # 如果没有粗体，返回原文
    return markdown_text

def answer_equal(pred, golden, question_type):
    print(pred, golden, question_type)
    origin_pred = pred
    pred = extract_bold_text_or_return_original(pred)
    if not isinstance(pred, str):
        return False
    if question_type == "qa":
        if isinstance(golden, list) and golden[0] in ['point1', 'point2']:
            golden = golden[0].strip()
        print(pred, golden)
        max_length = len(golden)
        number_answer = word_to_digit(pred)
        if number_answer:
            return str(number_answer) == golden or pred[:max_length] == golden
        return pred[:max_length].lower() == golden.lower()
    else:
        # if isinstance(pred, str) and isinstance(golden, str):
        #     return pred.lower() == golden.lower()
        # print('equal', pred, golden)
        return pred.lower() == golden.lower()

def get_answer_lines(answer):
    return answer.split('\n')[0]


# def parser_answer(answer):
#     if isinstance(answer, list):
#         answer = answer[0]
#     # print('first answer', answer)
#     origin_answer = answer
#     answer = extract_bold_text_or_return_original(answer.strip())
#     answer_line = get_answer_lines(answer) if '\n' in answer else answer
#     answer_chars = answer_line[:3].strip()
#     CHOOSE_OPTIONS = "ABCDEFGHIJ"

#     for _c in answer_chars:
#         if _c in CHOOSE_OPTIONS:
#             return _c
#     # print('answer', answer, answer_chars)
#     # print('origin_answer', origin_answer)
#     answer_line = get_answer_lines(origin_answer) if '\n' in origin_answer else origin_answer
#     # print('answer_line', answer_line)
#     answer_chars = answer_line[:3].strip()
#     # print('answer_chars', answer_chars)
#     for _c in answer_chars:
#         if _c in CHOOSE_OPTIONS:
#             return _c
#     # print('ori answer', origin_answer)
#     return None

def parser_answer(answer, options):
    if isinstance(answer, list):
        answer = answer[0]
    # print('first answer', answer)
    origin_answer = answer
    answer = extract_bold_text_or_return_original(answer.strip())
    # print('bold', answer)
    answer_line = get_answer_lines(answer) if '\n' in answer else answer
    answer_chars = answer_line[:3].strip()
    # print('answer_chars', answer_chars)
    CHOOSE_OPTIONS = "ABCDEFGHIJ"[:len(options)]
    # print('CHOOSE_OPTIONS', CHOOSE_OPTIONS)

    bold_result = None
    for _c in answer_chars:
        if _c in CHOOSE_OPTIONS:
            bold_result = _c
    # print('answer', answer, answer_chars)
    # print('origin_answer', origin_answer)
    answer_line = get_answer_lines(origin_answer) if '\n' in origin_answer else origin_answer
    # print('answer_line', answer_line)
    answer_chars = answer_line[:3].strip()
    # print('answer_chars', answer_chars)
    result = None
    for _c in answer_chars:
        if _c in CHOOSE_OPTIONS:
            result = _c
    # print('ori answer', origin_answer)
    return [bold_result, result]

# def get_category(ldct: dict):
#     if not ldct:
#       return f"UNK"
#     L1 = ldct['L1']
#     L2 = ldct['L2']
#     L3 = ldct['L3']
#     return f"{L1}_{L2}_{L3}"

def get_category(ldct: dict):
    if not ldct:
      return f"UNK"
    L1 = ldct.get('L1', 'L1_UNK')
    L2 = ldct.get('L2', 'L2_UNK')
    L3 = ldct.get('L3', 'L3_UNK')
    return f"{L1}_{L2}_{L3}"

def batch_list_add(category_infos, key):
    for category_info in category_infos:
        category_info[key] += 1
    return category_infos

def parser_eval_file(file_path, showcase=False):
    with open(file_path, 'r') as f:
        eval_result = json.load(f)
    
    total_count = 0
    correct_count = 0
    miss_understanding = 0
    parser_error = 0
    error_case_index = []
    rt = {}

    category_result = {}
    
    for eval_index, eval_info in eval_result.items():
        try:
            origin_data = eval_info['origin']
            golden_answer = get_answer_option(origin_data)
            if golden_answer is None:
                print('golden none')
                print(origin_data)
            question_type = 'choice' if eval_info['origin']['options'] else 'qa'
            options = eval_info['origin'].get('options')
            predict_text = eval_info['text_outputs']
            category_list = origin_data.get('category', [])
            if isinstance(category_list, dict):
                category_list = [category_list]
            categories = []
            for _i, category_dct in enumerate(category_list):
                category = get_category(category_dct)
                categories.append(category)
            #category_info = category_result.get(category, {'correct_count': 0, 'total_count': 0, 'miss_understanding': 0})
            category_infos = [category_result.get(category, {'correct_count': 0, 'total_count': 0, 'miss_understanding': 0}) for category in categories]
            #import pdb; pdb.set_trace()
            predict_answer = parser_answer(predict_text, options) if question_type == 'choice' else predict_text[0]
            # print({'predict_text': predict_text, 'predict_answer':predict_answer, 'golden_answer': golden_answer})
            bold_answer = None
            if question_type == 'choice':
                bold_answer, predict_answer = predict_answer
                if (bold_answer and predict_answer) and bold_answer != predict_answer:
                    predict_answer = None
            
            #if predict_answer == golden_answer:
            if question_type == 'choice' and answer_equal(bold_answer, golden_answer, question_type):
                correct_count += 1
                #category_info['correct_count'] += 1
                category_infos = batch_list_add(category_infos, 'correct_count')
            elif answer_equal(predict_answer, golden_answer, question_type):
                correct_count += 1
                #category_info['correct_count'] += 1
                category_infos = batch_list_add(category_infos, 'correct_count')
            else:
                if showcase:
                    error_case_index.append(eval_index)

            if not (bold_answer or predict_answer):
                miss_understanding += 1
                #category_info['miss_understanding'] += 1
                category_infos = batch_list_add(category_infos, 'miss_understanding')
            total_count += 1
            #category_info['total_count'] += 1
            category_infos = batch_list_add(category_infos, 'total_count')
            for category, category_info in zip(categories, category_infos):
                category_result[category] = category_info
        except Exception as e:
            #import pdb; pdb.set_trace()
            parser_error += 1
            print(f"Error to parser {str(eval_info)}\n File: {file_path} Eval: {eval_index}")
            print("Exception type:", type(e).__name__)
            print("Exception message:", e)
            print("Stack trace:")
            traceback.print_exc()
              
    precision = correct_count / total_count
    recall = correct_count / total_count  # Assuming all predictions are relevant in this context

    for category, info in category_result.items():
        cprecision = info['correct_count'] / info['total_count']
        rt[category] = {
          'precision': cprecision,
          "correct_count": info['correct_count'],
          'total': info['total_count'],
          "total_count": info['total_count'],
        }

    rt['total'] = {
        "precision": precision,
        "recall": recall,
        "correct_count": correct_count,
        "total_count": total_count,
        "miss_understanding": miss_understanding,
        "parser_error": parser_error
    }
    if showcase:
        rt['total']['cases'] = error_case_index
    
    return json.dumps(rt, indent=2, ensure_ascii=False)


def get_all_jsonl_files(directory="."):
    """
    返回指定目录下所有 .jsonl 文件的路径列表。

    参数:
        directory (str): 要搜索的目录，默认为当前目录。

    返回:
        List[str]: .jsonl 文件的路径列表。
    """
    jsonl_files = []
    
    # 遍历目录下的所有文件
    for file_name in os.listdir(directory):
        # 检查文件扩展名是否为 .jsonl
        if file_name.endswith(".jsonl"):
            # 获取完整路径并添加到列表中
            jsonl_files.append(os.path.join(directory, file_name))
    
    return jsonl_files


if __name__ == "__main__":
    # 设置参数解析
    parser = argparse.ArgumentParser(description="Process JSONL files for evaluation.")    
    # 添加参数
    parser.add_argument('--data_dir', type=str, default="./eval_output", help="要搜索的目录或 jsonl 文件路径")
    parser.add_argument("--test", action="store_true", help="Test Case for debug")
    parser.add_argument("--showcase", action="store_true", help="Output Error Case Index")        
    # 解析参数
    args = parser.parse_args()
    # 获取命令行参数
    data_dir = args.data_dir
    showcase = args.showcase
    data_paths = get_all_jsonl_files(data_dir)
    
    # 创建一个最终的结果字典
    final_result = {"total": {}}
    
    for data_path in data_paths:
        if 'nyu_v2' in data_path: continue
        print(f"START EVAL FILE: {data_path}")
        result = parser_eval_file(data_path, showcase)
        result_dict = json.loads(result)
        final_result[data_path] = result_dict  # 将每个文件的结果存储在final_result中
        final_result['total'][data_path] = result_dict['total']
        print(json.dumps(result_dict, indent=2, ensure_ascii=False))
        print(f"END EVAL FILE: {data_path}")
    
    # 将结果保存为 metric.json 文件
    output_path = os.path.join(data_dir, 'metric.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(final_result, f, indent=2, ensure_ascii=False)
    
    print(f"Final evaluation results saved to {output_path}")
