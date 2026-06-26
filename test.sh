#!/usr/bin/env bash
set -euo pipefail

# Example 1: equivalent to graphUQ command style
python test.py \
  inference=temperature \
  model_name=amazon/chronos-t5-base

# Example 2: tourism dataset
# python test.py \
#   inference=tourism \
#   model_name=amazon/chronos-t5-base

PYTHONPATH=src python test.py \
  inference=temperature \
  model_name=amazon/chronos-t5-base \
  result_name=second

sleep 7200

export PYTHONPATH=src
python test.py -m exp_name=grid \
  model_name=amazon/chronos-t5-tiny \
  inference=temperature,tourism,nn5_daily,nn5_weekly,m3_monthly,m4_hourly

python test.py -m exp_name=may \
  model_name=amazon/chronos-t5-tiny \
  inference=temperature,tourism,nn5_daily,nn5_weekly,m3_monthly,m4_hourly


python test.py -m result_name=exp \
  inference=nn5_weekly

python test.py -m exp_name=long \
  result_name=exp \
  inference=tourism_long,traffic_long,rain_long,solar_long,mintemp_long,maxtemp_long




export PYTHONPATH=src
python test.py -m exp_name=mase-10 \
  result_name=exp \
  inference=t_mean,tourism_monthly,m4_hourly,nn5_daily,nn5_weekly,m3_monthly \
  inference.multiple_cfg.num_samples=10

export PYTHONPATH=src
python test.py -m exp_name=sundial \
  model_name=thuml/sundial-base-128m \
  result_name=exp \
  inference=tourism_monthly,nn5_daily,nn5_weekly,m3_monthly
