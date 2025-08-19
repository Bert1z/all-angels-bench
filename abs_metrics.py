import requests
import json
import sys
import os
import glob
import traceback
import re


input_path = sys.argv[1]
# output_path = sys.argv[2]


def depth_res_metrics(prediction, groundtruth):
    return abs(prediction - groundtruth) / groundtruth
 


with open(input_path, 'r', encoding='utf-8') as f:
    data = json.load(f)
    results = []
    preds = []
    gts = []
    for k, v in data.items():
        try:
            pred = v['text_outputs'][0]
            answer = v['origin']['answer']
            # pred_match = re.findall('\d+\.\d+\s+meters', pred)
            
            pred = float(pred.replace('meters', ''))
            answer = float(answer.replace('meters', ''))
        except Exception as e:
            print(e)
            print(v['text_outputs'][0], v['origin']['answer'])
            continue

        res_metric = depth_res_metrics(pred, answer)
        if res_metric > 10:
            print('!!!', pred, answer, res_metric)
        results.append( res_metric)
        preds.append(pred)
        gts.append(answer)
    print(max(preds), max(gts))

print('abs depth result')
print(sum(results) / len(results), len(results))

refined_results = [res for res in results if res < 15]
# remove noise result
print('refined abs depth result')
print(sum(refined_results) / len(refined_results), len(refined_results))
