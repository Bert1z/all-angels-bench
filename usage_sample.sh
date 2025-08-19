# post
python post_eb45a3b.py ./benchmark_2.1.3/data/common/$file $output/$file $url

# metric for nyu
python abs_metrics.py $nyu_result


# metric for da-2k, all-angles-bench
python metric_v2.py --data_dir $dir_of_result

