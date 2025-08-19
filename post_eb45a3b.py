import requests
import json
import sys
import os
import glob
import traceback
import re


url = "http://10.54.85.86:8510/generate"
url = "http://10.255.119.13:8507/generate"
# EB45TM-DPO-v16p3
url = "http://10.255.119.13:8516/generate"
# DPO_v16p3 (low)
url = "http://10.54.108.209:8190/v1/chat/completions"
model_name = 'vl'


model_dict = {
    'eb45_a47b': {
        'url':"http://tjzj-inf-sci-k8s-hzz1-h62ni7-1007.tjzj.baidu.com:8190/v1/chat/completions",
        'model_name':'ernie-4_5-turbo-vl-32k'
    },
    'eb45_a3b': {
        'url': "http://tjzj-inf-sci-k8s-hzz1-h62ni7-1007.tjzj.baidu.com:8190/v1/chat/completions",
        'model_name': 'ernie-4_5-vl-28b-a3b'
    }
}




input_path = sys.argv[1]
output_path = sys.argv[2]
url = sys.argv[3] if len(sys.argv) > 3 else url
if not url.startswith('http') and url in model_dict:
    _url, model_name = model_dict[url]['url'], model_dict[url]['model_name']
    url = _url
print(url)
print(model_name)
# input_path = '/home/work/guirui01/synthetic/baidu/personal-code/SyntheticData/syntheticdata/output/benchmarks_250410/multi_view_qa_250410_eval.json'
# output_path = '/home/work/guirui01/synthetic/baidu/personal-code/SyntheticData/syntheticdata/output/test_pres.json'

def load_data(data_path):
    datas = []
    with open(data_path, 'r', encoding='utf-8') as f:
        for l in f:
            datas.append(json.loads(l))
    return datas


def generate_choice(choices, answer):
    answer_idx = choices.index(answer)
    prompt = ''
    for i, choice in enumerate(choices):
        prompt += chr(ord('A') + i) + '. ' + choice  + '\n'
    answer_choice = chr(ord('A') + answer_idx)
    return prompt, answer_choice

def get_url_prefix(data_file):
    pbn = os.path.basename(data_file)
    benchmark_name = pbn.split('_')[0]
    if benchmark_name in ["scienceqa", "ccbench", "magnifierbench", "mmmu", "mmbench",
        "mmbench_cn", "qbench", "qbench_cn", "seedbench", "seedbenchv2", "mathvista", "stem",
        "vstar", "mmvp", "cmmmu", "mmc"]:
        url_prefix = f"https://bj.bcebos.com/v1/nlp-sr-share/data/benchmark/helm/vqa_choice"
    elif benchmark_name in ["aokvqa"]:
        url_prefix = f"https://bj.bcebos.com/v1/nlp-sr-share/data/benchmark/helm/"

    # judge
    elif benchmark_name in ["pope_adversarial", "pope_popular", "pope_random", "mme"]:
        url_prefix = f"https://bj.bcebos.com/v1/nlp-sr-share/data/benchmark/helm/vqa_choice"
    # elif benchmark_name in ["realworldqa"]:
    #     self.url_prefix = f"{local_images_dir}/"
    else:
        url_prefix = ""
    return url_prefix


def post_ebmm(data, url_prefix):
    question = data['question']
    # questions = question.split('<image>')
    questions = re.split('<image_?[0-9]?>', question)
    text_utterance = []
    images = data['image'] if isinstance(data['image'], list) else [data['image']]
    image_utterance = [
        {
            "type": "image_url",
            "image_url": {
                "url": url if (url.startswith('http') or url.startswith('bos')) else url_prefix + '/' + url,
                "detail": "high"
            }
        } for url in images
    ]
    utterance = []

    for ques in questions:
        if not ques.strip():
            text_utterance.append('')
        else:
            text_utterance.append(
                {
                    "type": "text",
                    "text": ques.strip()
                }
            )
    # while text_utterance or image_utterance:
    #     if text_utterance:
    #         item = text_utterance.pop(0)
    #         if item != '':
    #             utterance.append(item)
    #     if image_utterance:
    #         item = image_utterance.pop(0)
    #         utterance.append(item)
    while image_utterance:
        item = image_utterance.pop(0)
        utterance.append(item)
    while text_utterance:
        item = text_utterance.pop(0)
        if item != '':
            utterance.append(item)
 
    # print(utterance)
    last_text_idx = 0
    for i in range(len(utterance)):
        if utterance[i].get('text'):
            last_text_idx = i
    

    options = []
    if data.get('choices'):
        options = data['choices']
    elif data['info'].get('options'):
        options = data['info'].get('options')
    elif data.get('options'):
        options = data.get('options')

    answer = ''
    answer_choice = ''
    prompt = ''
    if options:
        if 'answer' in data:
            answer = data['answer']
        else:
            answer = data['choices'][data['correct_choice']]
        prompt, answer_choice = generate_choice(data['choices'], answer)
        # utterance[-1]['text'] = utterance[-1]['text'] + '\n' + prompt
    else:
        # # if isinstance(data['answer'], list):
        # answer = data['answer'][0]
        # # else:
        # #     answer = data['answer']
        if isinstance(data['answer'], list):
            answer = data['answer'][0]
        else:
            answer = data['answer']
    # print(options, answer_choice, prompt, answer)
    if not answer:
        correct_choice = item['correct_choice']
        answer = options[int(correct_choice)]

    if prompt.strip() not in utterance[last_text_idx]['text']:
        # utterance[last_text_idx]['text'] = f"{utterance[last_text_idx]['text']}\n{prompt}\n\nGive the selected option in bold on the first line, followed by an explanation starting from the second line.\n"
        # utterance[last_text_idx]['text'] = f"{utterance[last_text_idx]['text']}\nOptions:\n{prompt}\nGive the selected option directly."
        # utterance[last_text_idx]['text'] = f"{utterance[last_text_idx]['text']}\nOptions:\n{prompt}\nAnswer with the option's letter from the given choices directly."
        utterance[last_text_idx]['text'] = f"{utterance[last_text_idx]['text']}\nOptions:\n{prompt}\nPlease just give a single correct letter choice in A, B, C, D, E, F, etc. Your answer should be formated as 'Final Answer: $LETTER' (without quotes) where LETTER is one of options.\nFinal Answer: "

    # else:
    #     utterance[last_text_idx]['text'] = f"{utterance[last_text_idx]['text']}\n\nGive the selected option in bold on the first line, followed by an explanation starting from the second line.\n"
    print(utterance)

    request = {
                    # "model": "vl",
                    "model": model_name,
                    "messages": [
                        {
                        "role": "user",
                        "content": utterance
                        }
                    ],
                    "top_p": 0.8,
                    "temperature": 0.2,
                    "max_tokens": 16384,
                    "metadata": {
                        "add_generation_prompt": True,
                        "enable_thinking": False,
                        "reasoning_max_tokens": 12288
                    }
                    }
    payload = json.dumps(request)
    headers = {
    'Content-Type': 'application/json'
    }

    response = requests.request("POST", url, headers=headers, data=payload)
    print(url)
    # print('response text')
    # print(response.text)
    response = json.loads(response.text)
    
    return request, response


def main(input_path, output_path):
    datas = load_data(input_path)
    url_prefix = get_url_prefix(input_path)
    results = {}
    for data in datas:
        done = False
        for i in range(3):
            try:
                if done:
                    break
                request, response = post_ebmm(data, url_prefix)
                print('request:')
                print(json.dumps(request, ensure_ascii=False))
                print('response:')
                print(json.dumps(response, ensure_ascii=False))
                response_text = response['choices'][0]['message']['content']

                options = []
                if data.get('choices'):
                    options = data['choices']
                elif data['info'].get('options'):
                    options = data['info'].get('options')
                elif data.get('options'):
                    options = data.get('options')

                answer = ''
                answer_choice = ''
                if options:
                    if 'answer' in data:
                        answer = data['answer']
                    else:
                        answer = data['choices'][data['correct_choice']]
                    # prompt, answer_choice = generate_choice(data['choices'], answer)
                    # utterance[-1]['text'] = utterance[-1]['text'] + '\n' + prompt
                else:
                    # # if isinstance(data['answer'], list):
                    # answer = data['answer'][0]
                    # # else:
                    # #     answer = data['answer']
                    if isinstance(data['answer'], list):
                        answer = data['answer'][0]
                    else:
                        answer = data['answer']
                # if not answer:
                #     correct_choice = item['correct_choice']
                #     answer = options[int(correct_choice)]
    
                print('answer:', answer)
                result = {
                            'origin': data,
                            'question': data['question'],
                            'text_outputs': [response_text],
                            'inference_result': {
                                'status': 'succeed',
                                'text_outputs': [response_text],
                            },
                            'category': data.get('category', ''),
                            'tag2.0': data['info'].get('tag2.0', {}).get('no_image', ''),
                            'request': request
                        }
                
                if not result['origin'].get('options'):
                    result['origin']['options'] = result['origin'].get('choices',[])
                result['origin']['answer'] = answer

                results[str(len(results) + 1)] = result
                done = True
            except Exception as e:
                print(e)
                traceback.print_exc()
                print(data)
        # if len(results) >= 10:
        #     break
    with open(output_path, 'w', encoding='utf-8') as fw:
        json.dump(results, fw, ensure_ascii=False, indent=4)


if __name__ == '__main__':
    if os.path.isdir(input_path) and os.path.isdir(output_path):
        for file in glob.glob(os.path.join(input_path, '*.jsonl')):
            if 'benchmark_3dsrbench_noflip' in file:
                continue
            filename = os.path.basename(file)
            main(file, os.path.join(output_path, filename))
    else:   
        main(input_path, output_path)
