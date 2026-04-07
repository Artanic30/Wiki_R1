# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import copy
import os
import re
from collections import defaultdict
from typing import List, Optional, Union

import datasets
import numpy as np
import torch
from omegaconf import DictConfig, ListConfig
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer, ProcessorMixin

import verl.utils.torch_functional as verl_F
from verl.utils.model import compute_position_id_with_mask
from verl.utils.dataset.vision_utils import process_image, process_image_kivqa, process_video
import json
from tqdm import tqdm
import random
import ray

def debug_point():
    import torch.distributed as dist
    if dist.is_initialized():  # 检查是否已初始化分布式
        if dist.get_rank() == 0:
            import ipdb;
            ipdb.set_trace()
        dist.barrier()
    else:
        import ipdb;
        ipdb.set_trace()  # 单机模式直接进入调试


def truncate_words(text, k):
    words = text.split()  # 按空格分割单词
    truncated = ' '.join(words[:k])  # 取前 k 个单词，并用空格重新组合
    if len(words) > k:  # 如果原文本比 k 长，加省略号
        truncated += " ..."
    return truncated


def collate_fn(data_list: list[dict]) -> dict:
    tensors = defaultdict(list)
    non_tensors = defaultdict(list)

    for data in data_list:
        for key, val in data.items():
            if isinstance(val, torch.Tensor):
                tensors[key].append(val)
            else:
                non_tensors[key].append(val)

    for key, val in tensors.items():
        tensors[key] = torch.stack(val, dim=0)

    for key, val in non_tensors.items():
        non_tensors[key] = np.array(val, dtype=object)

    return {**tensors, **non_tensors}


class RLHFDataset(Dataset):
    """
    We assume the dataset contains a column that contains prompts and other information
    """

    def __init__(
            self,
            data_files: Union[str, List[str]],
            tokenizer: PreTrainedTokenizer,
            config: DictConfig,
            processor: Optional[ProcessorMixin] = None,
    ):
        if not isinstance(data_files, (List, ListConfig)):
            data_files = [data_files]

        self.data_files = copy.deepcopy(data_files)
        self.original_data_files = copy.deepcopy(data_files)  # use for resume
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config

        self.cache_dir = os.path.expanduser(config.get("cache_dir", "~/.cache/verl/rlhf"))
        self.prompt_key = config.get("prompt_key", "prompt")
        self.image_key = config.get("image_key", "images")
        self.video_key = config.get("video_key", "videos")
        self.max_prompt_length = config.get("max_prompt_length", 1024)

        self.return_raw_chat = config.get("return_raw_chat", False)
        self.truncation = config.get("truncation", "error")
        self.filter_overlong_prompts = config.get("filter_overlong_prompts", True)

        self.num_workers = config.get("filter_overlong_prompts_workers", max(1, os.cpu_count() // 4))
        self.num_workers = min(self.num_workers, os.cpu_count())

        # whether to store the dataset in state_dict()
        # default not store
        self.serialize_dataset = False
        self._download()
        self._read_files_and_tokenize()

    def _download(self, use_origin_parquet=False):
        from verl.utils.fs import copy_to_local

        data_files = self.data_files if not use_origin_parquet else self.original_data_files
        for i, parquet_file in enumerate(data_files):
            self.data_files[i] = copy_to_local(src=parquet_file, cache_dir=self.cache_dir)

    def _read_files_and_tokenize(self):
        dataframes = []
        for parquet_file in self.data_files:
            # read parquet files and cache
            dataframe = datasets.load_dataset("parquet", data_files=parquet_file)["train"]
            dataframes.append(dataframe)
        self.dataframe: datasets.Dataset = datasets.concatenate_datasets(dataframes)

        print(f"dataset len: {len(self.dataframe)}")

        # filter out too long prompts
        if self.filter_overlong_prompts:
            tokenizer = self.tokenizer
            prompt_key = self.prompt_key
            self.dataframe = self.dataframe.filter(
                lambda doc: len(tokenizer.apply_chat_template(doc[prompt_key],
                                                              add_generation_prompt=True)) <= self.max_prompt_length,
                num_proc=self.num_workers,
                desc=f"Filtering prompts longer than {self.max_prompt_length} tokens",
            )

            print(f"filter dataset len: {len(self.dataframe)}")

    def resume_dataset_state(self):
        self.serialize_dataset = not hasattr(self, "original_data_files")
        # resume dataframe if not it's serialized in data.pt
        if not self.serialize_dataset:
            self._download(use_origin_parquet=True)  # download and resume from original parquet files
            self._read_files_and_tokenize()
        else:
            print(r"old dataloader ckpt file is used, please train from scratch for better ckpt performance")

    def __len__(self):
        return len(self.dataframe)

    def _build_messages(self, example: dict):
        messages: list = example.pop(self.prompt_key)

        if self.image_key in example or self.video_key in example:
            for message in messages:
                content = message["content"]
                content_list = []
                for segment in re.split("(<image>|<video>)", content):
                    if segment == "<image>":
                        content_list.append({"type": "image"})
                    elif segment == "<video>":
                        content_list.append({"type": "video"})
                    else:
                        content_list.append({"type": "text", "text": segment})

                message["content"] = content_list

        return messages

    def _customized_build_messages(self, example: dict):
        messages: list = example.pop(self.prompt_key)
        if self.image_key in example or self.video_key in example:
            for message in messages:
                content = message["value"]
                content_list = []
                for segment in re.split("(<image>|<video>)", content):
                    if len(segment) == 0:
                        continue
                    if segment == "<image>":
                        content_list.append({"type": "image"})
                    elif segment == "<video>":
                        content_list.append({"type": "video"})
                    else:
                        content_list.append({"type": "text", "text": segment})

                message["content"] = content_list

        return messages

    def __getitem__(self, item):
        """
        Note that we also return the raw_input_ids so that it can be combined with other chat template
        """
        row_dict: dict = self.dataframe[item]
        messages = self._customized_build_messages(row_dict)
        model_inputs = {}

        if self.processor is not None:
            from verl.utils.dataset.vision_utils import process_image, process_video

            raw_prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            multi_modal_data = {}

            images = None
            # debug_point()
            if self.image_key in row_dict:
                images = process_image(row_dict.pop(self.image_key))
                multi_modal_data["image"] = images

            videos = None
            if self.video_key in row_dict:
                videos = [process_video(video) for video in row_dict.pop(self.video_key)]
                multi_modal_data["video"] = [video.numpy() for video in videos]

            model_inputs = self.processor(text=[raw_prompt], images=images, videos=videos, return_tensors="pt")

            input_ids = model_inputs.pop("input_ids")
            attention_mask = model_inputs.pop("attention_mask")

            if "second_per_grid_ts" in model_inputs:
                model_inputs.pop("second_per_grid_ts")

            # There's a trap here, multi_modal_inputs has to be a dict, not BatchFeature
            row_dict["multi_modal_data"] = multi_modal_data
            row_dict["multi_modal_inputs"] = dict(model_inputs)

            # second_per_grid_ts isn't used for training, just for mrope
            row_dict["multi_modal_inputs"].pop("second_per_grid_ts", None)

        else:
            raw_prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            model_inputs = self.tokenizer(raw_prompt, return_tensors="pt", add_special_tokens=False)
            input_ids = model_inputs.pop("input_ids")
            attention_mask = model_inputs.pop("attention_mask")

        input_ids, attention_mask = verl_F.postprocess_data(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=self.max_prompt_length,
            pad_token_id=self.tokenizer.pad_token_id,
            left_pad=True,
            truncation=self.truncation,
        )

        if self.processor is not None and self.processor.image_processor.__class__.__name__ == "Qwen2VLImageProcessor":
            from verl.models.transformers.qwen2_vl import get_rope_index

            position_ids = [
                get_rope_index(
                    self.processor,
                    input_ids=input_ids[0],
                    image_grid_thw=model_inputs.get("image_grid_thw"),
                    video_grid_thw=model_inputs.get("video_grid_thw"),
                    second_per_grid_ts=model_inputs.get("second_per_grid_ts"),
                    attention_mask=attention_mask[0],
                )
            ]  # (1, 3, seq_len)

        else:
            position_ids = compute_position_id_with_mask(attention_mask)

        row_dict["input_ids"] = input_ids[0]
        row_dict["attention_mask"] = attention_mask[0]
        row_dict["position_ids"] = position_ids[0]

        raw_prompt_ids = self.tokenizer.encode(raw_prompt, add_special_tokens=False)
        if len(raw_prompt_ids) > self.max_prompt_length:
            if self.truncation == "left":
                raw_prompt_ids = raw_prompt_ids[-self.max_prompt_length:]
            elif self.truncation == "right":
                raw_prompt_ids = raw_prompt_ids[: self.max_prompt_length]
            elif self.truncation == "error":
                raise RuntimeError(f"Prompt length {len(raw_prompt_ids)} is longer than {self.max_prompt_length}.")

        row_dict["raw_prompt_ids"] = raw_prompt_ids
        # encode prompts without chat template
        if self.return_raw_chat:
            row_dict["raw_prompt"] = messages

        # add index for each prompt
        index = row_dict.get("extra_info", {}).get("index", 0)
        row_dict["index"] = index

        return row_dict

    def __getstate__(self):
        if not self.serialize_dataset:
            state = self.__dict__.copy()

            if "dataframe" in state:
                del state["dataframe"]
            return state

        return self.__dict__.copy()


class KIVQADataset(Dataset):
    """
    We assume the dataset contains a column that contains prompts and other information
    """

    def __init__(
            self,
            data_files: Union[str, List[str]],
            candidate_path: str,
            tokenizer: PreTrainedTokenizer,
            config: DictConfig,
            processor: Optional[ProcessorMixin] = None,
    ):
        if not isinstance(data_files, (List, ListConfig)):
            data_files = [data_files]

        self.data_files = copy.deepcopy(data_files)
        self.original_data_files = copy.deepcopy(data_files)  # use for resume
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config

        self.cache_dir = os.path.expanduser(config.get("cache_dir", "~/.cache/verl/rlhf"))
        self.prompt_key = config.get("prompt_key", "prompt")
        self.image_key = config.get("image_key", "images")
        self.video_key = config.get("video_key", "videos")
        self.max_prompt_length = config.get("max_prompt_length", 1024)

        self.return_raw_chat = config.get("return_raw_chat", False)
        self.truncation = config.get("truncation", "error")
        self.filter_overlong_prompts = config.get("filter_overlong_prompts", True)

        self.num_workers = config.get("filter_overlong_prompts_workers", max(1, os.cpu_count() // 4))
        self.num_workers = min(self.num_workers, os.cpu_count())

        # whether to store the dataset in state_dict()
        # default not store
        self.serialize_dataset = False
        # self._download()
        self._read_files_and_tokenize()

        # load related data
        with open(config.oven_id2path_path, 'r') as f:
            oven_id2path = json.load(f)

        with open(candidate_path, 'r') as f:
            self.candidate_results = json.load(f)

        with open(config.kb_file, 'r') as f:
            kb = json.load(f)
        self.kb_dict = {_['url']: _ for _ in kb}

        # deal with duplicate candidate
        for data_name, curr_cand in self.candidate_results.items():
            in_set = []
            update_cand = []
            for a_cand, _ in curr_cand:
                if a_cand in in_set:
                    continue
                else:
                    in_set.append(a_cand)
                    update_cand.append([a_cand, _])
            self.candidate_results[data_name] = update_cand

        # deal with missing kb
        for data_name, curr_cand in self.candidate_results.items():
            update_cand = []
            for a_cand, _ in curr_cand:
                if a_cand in self.kb_dict.keys():
                    update_cand.append([a_cand, _])
            self.candidate_results[data_name] = update_cand

        self.candidate_topk = config.run_config.candidate_topk

        annotation = []
        for item in tqdm(self.dataframe, desc='initialize dataset'):
            flag = True
            img_path = oven_id2path[item['dataset_image_ids']]
            img_path = os.path.join('data/source', img_path)

            if not os.path.exists(img_path):
                flag = False

            # # for testing, repeat image 5 times
            item['image_path'] = img_path
            item['question_id'] = item['data_id']

            curr_id = item['data_id']
            # for debug
            # candidates = self.candidate_results['infoseek_val_00000000'][:self.candidate_topk]
            candidates = self.candidate_results[curr_id][:self.candidate_topk]
            candidates_url = [_[0] for _ in candidates]

            if item['wikipedia_url'] not in candidates_url and (not config.run_config.include_none_above):
                # mimic random
                candidates[-1] = [item['wikipedia_url'], 1.0]

            curr_out = item.copy()
            curr_out['candidate'] = candidates
            curr_out['candidate_all'] = self.candidate_results[curr_id][:50]
            curr_out['tuple_data_id'] = curr_id

            if flag:
                annotation.append(curr_out)
            else:
                continue

        # sample training data
        self.data_ratio = config.run_config.data_ratio
        num_data_used = int(len(annotation) * self.data_ratio)
        random.shuffle(annotation)
        annotation = annotation[:num_data_used]

        self.use_kb_image = config.run_config.use_kb_image
        self.additional_cand_text = config.run_config.additional_cand_text
        self.prompt_type = config.run_config.prompt_type
        self.include_none_above = config.run_config.include_none_above

        annotation = self.filter_out_too_long_prompts(annotation)
        self.annotation = annotation

        print(f'Finally obtain {len(self.annotation)} samples')
        # debug_point()
        # for _ in range(self.__len__()):
        #     self.__getitem__(_)

        return

    def _download(self, use_origin_parquet=False):
        from verl.utils.fs import copy_to_local

        data_files = self.data_files if not use_origin_parquet else self.original_data_files
        for i, parquet_file in enumerate(data_files):
            self.data_files[i] = copy_to_local(src=parquet_file, cache_dir=self.cache_dir)

    def _read_files_and_tokenize(self):
        dataframes = []
        for parquet_file in self.data_files:
            # read parquet files and cache
            file_extension = os.path.splitext(parquet_file)[1]
            if file_extension == '.parquet':
                dataframe = datasets.load_dataset("parquet", data_files=parquet_file)["train"]
            elif file_extension == '.json':
                dataframe = datasets.load_dataset("json", data_files=parquet_file)["train"]
            else:
                raise NotImplementedError
            dataframes.append(dataframe)
        self.dataframe: datasets.Dataset = datasets.concatenate_datasets(dataframes)

        print(f"dataset len: {len(self.dataframe)}")

    def filter_out_too_long_prompts(self, annotation):
        filtered_annotation = []
        for example in tqdm(annotation):
            _, row_prompt, _ = self.make_message(example)
            if len(row_prompt) <= self.max_prompt_length:
                filtered_annotation.append(example)

        print(f"filter dataset len: {len(filtered_annotation)}")
        return filtered_annotation

    def resume_dataset_state(self):
        self.serialize_dataset = not hasattr(self, "original_data_files")
        # resume dataframe if not it's serialized in data.pt
        if not self.serialize_dataset:
            self._download(use_origin_parquet=True)  # download and resume from original parquet files
            self._read_files_and_tokenize()
        else:
            print(r"old dataloader ckpt file is used, please train from scratch for better ckpt performance")

    def __len__(self):
        # if len(self.annotation) > 3200:
        #     return len(self.annotation) - 3200
        return len(self.annotation)

    def make_message(self, example):
        image_path = []

        # format conversation
        gt_url = example['wikipedia_url']

        # candidate part
        cand_url, cand_score = zip(*example['candidate'])
        cand_url_all, _ = zip(*example['candidate_all'])

        cand_kb = [self.kb_dict[_] for _ in cand_url]
        candidate_content_message = [{
            "type": "text",
            "text": 'Here are some articles:\n'
        }]

        if self.additional_cand_text:
            one_cand_format = '[ARTICLE{count}]: {title}.\n{intro}{cand_text}\n'
        else:
            one_cand_format = '[ARTICLE{count}]: {cand_text}\n'

        gt_in_cand = False
        for count, curr_cand in enumerate(cand_kb):
            if str(count) not in example['ret'].keys():
                continue

            if curr_cand['url'] == gt_url:
                gt_in_cand = True

            cand_text = example['ret'][str(count)]

            if self.additional_cand_text:
                if 'KB_text' in curr_cand.keys():
                    intro_part = truncate_words(curr_cand['KB_text'], 80)
                else:
                    intro_part = truncate_words(curr_cand['section_texts'][0], 80)

                if f"{curr_cand['title']} " == intro_part[:len(f"{curr_cand['title']} ")]:
                    intro_part = intro_part[len(f"{curr_cand['title']} "):]
                if intro_part[:-len(' ...')] in cand_text:
                    curr_text = one_cand_format.format(count=count, title=curr_cand['title'], intro='',
                                                       cand_text=cand_text)
                else:
                    curr_text = one_cand_format.format(count=count, title=curr_cand['title'], intro=f'{intro_part}\n',
                                                       cand_text=cand_text)
            else:
                curr_text = one_cand_format.format(count=count, cand_text=cand_text)

            curr_img = None
            for curr_i in curr_cand['image_urls']:
                if curr_i is None or 'http' in curr_i:
                    continue
                else:
                    curr_img = curr_i
                    break

            candidate_content_message.append({
                "type": "text",
                "text": curr_text
            })

            if (curr_img is not None) and self.use_kb_image:
                candidate_content_message.append({
                    "type": "image",
                })
                image_path.append(curr_img)

        # query part
        query_text = f"Here is a question:\n{example['question']}\n"

        query_content_message = [
            {"type": "text",
             "text": query_text},
            {"type": "image"},
        ]
        image_path.append(example['image_path'])

        if self.prompt_type == 'normal':
            instruction_text = "Given the articles, the question, and the image, first analyze the details in the image and " \
                               "compare them with the descriptions in each article. Describe the reasoning process in the <think> " \
                               "</think> tags, explicitly verifying how well each article's content aligns with the visual details " \
                               "in the image. Then, analyse the information provided in articles carefully and answer " \
                               "the question in <answer> </answer> tags."
        elif self.prompt_type == 'evidence':
            instruction_text = "Given the articles, the question, and the image, first analyze the details in the image and " \
                               "compare them with the descriptions in each article. Describe the reasoning process in the <think> " \
                               "</think> tags, explicitly verifying how well each article's content aligns with the visual details " \
                               "in the image. Then, carefully analyze the material to answer the question. " \
                               "Provide the supporting information from the material within the <evidence> </evidence> tags, " \
                               "and output the answer within the <answer> </answer> tags. (e.g. <think> your thinking </think> <evidence> your evidence </evidence> <answer> your answer </answer>)"

        else:
            raise NotImplementedError

        if self.include_none_above:
            instruction_text += "If the document does not provide sufficient " \
                                "information, output 'Not Answerable' (e.g. <answer> Not Answerable </answer>)"

        instruction_context_message = [
            {"type": "text",
             "text": instruction_text},
        ]

        final_content_message = [
            {"role": "user",
             "content": candidate_content_message + query_content_message + instruction_context_message
             },
        ]

        if gt_in_cand:
            gt_ans = example['answer']
        else:
            gt_ans = 'Not Answerable'

        ################################

        ## just for notification
        messages = final_content_message
        row_dict = {
            'data_source': 'infoseek',
            'ability': 'KIVQA',
            'reward_model': {
                "ground_truth": gt_ans,
            },
            'extra_info': {
                'index': example['tuple_data_id'],
                'raw_problem': example['question'],
                'gt_url': gt_url,
                'split': None
            },
            '__index_level_0__': example['tuple_data_id']
        }

        if self.return_raw_chat:
            row_dict["raw_prompt"] = messages

        if self.prompt_type == 'evidence':
            row_dict['extra_info']['all_material'] = '\n'.join(
                [_["text"] for _ in candidate_content_message if _['type'] == 'text'])

        raw_prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

        return image_path, raw_prompt, row_dict

    def __getitem__(self, item):
        """
        Note that we also return the raw_input_ids so that it can be combined with other chat template
        """
        # if len(self.annotation) > 3200:
        #     example: dict = self.annotation[item + 3200]
        # else:
        #     example: dict = self.annotation[item]

        example: dict = self.annotation[item]

        # # todo build up message
        image_path, raw_prompt, row_dict = self.make_message(example)

        assert self.processor is not None
        multi_modal_data = {}

        images = None
        if len(image_path) > 0:
            images = [process_image_kivqa(image) for image in image_path]
            # if self.image_key in row_dict:
            #     images = [process_image(image) for image in row_dict.pop(self.image_key)]
            multi_modal_data["image"] = images

        model_inputs = self.processor(text=[raw_prompt], images=images, return_tensors="pt")

        input_ids = model_inputs.pop("input_ids")
        attention_mask = model_inputs.pop("attention_mask")

        if "second_per_grid_ts" in model_inputs:
            model_inputs.pop("second_per_grid_ts")

        # There's a trap here, multi_modal_inputs has to be a dict, not BatchFeature
        row_dict["multi_modal_data"] = multi_modal_data
        row_dict["multi_modal_inputs"] = dict(model_inputs)

        # second_per_grid_ts isn't used for training, just for mrope
        row_dict["multi_modal_inputs"].pop("second_per_grid_ts", None)

        input_ids, attention_mask = verl_F.postprocess_data(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=self.max_prompt_length,
            pad_token_id=self.tokenizer.pad_token_id,
            left_pad=True,
            truncation=self.truncation,
        )

        if self.processor is not None and self.processor.image_processor.__class__.__name__ == "Qwen2VLImageProcessor":
            from verl.models.transformers.qwen2_vl import get_rope_index

            position_ids = [
                get_rope_index(
                    self.processor,
                    input_ids=input_ids[0],
                    image_grid_thw=model_inputs.get("image_grid_thw"),
                    video_grid_thw=model_inputs.get("video_grid_thw"),
                    second_per_grid_ts=model_inputs.get("second_per_grid_ts"),
                    attention_mask=attention_mask[0],
                )
            ]  # (1, 3, seq_len)

        else:
            position_ids = compute_position_id_with_mask(attention_mask)

        row_dict["input_ids"] = input_ids[0]
        row_dict["attention_mask"] = attention_mask[0]
        row_dict["position_ids"] = position_ids[0]

        raw_prompt_ids = self.tokenizer.encode(raw_prompt, add_special_tokens=False)
        if len(raw_prompt_ids) > self.max_prompt_length:
            if self.truncation == "left":
                raw_prompt_ids = raw_prompt_ids[-self.max_prompt_length:]
            elif self.truncation == "right":
                raw_prompt_ids = raw_prompt_ids[: self.max_prompt_length]
            elif self.truncation == "error":
                raise RuntimeError(f"Prompt length {len(raw_prompt_ids)} is longer than {self.max_prompt_length}.")

        row_dict["raw_prompt_ids"] = raw_prompt_ids
        # encode prompts without chat template

        # add index for each prompt
        index = row_dict.get("extra_info", {}).get("index", 0)
        row_dict["index"] = index

        return row_dict

    def __getstate__(self):
        if not self.serialize_dataset:
            state = self.__dict__.copy()

            if "dataframe" in state:
                del state["dataframe"]
            return state

        return self.__dict__.copy()


class KIVQAGtDataset(Dataset):
    """
    We assume the dataset contains a column that contains prompts and other information
    """

    def __init__(
            self,
            data_files: Union[str, List[str]],
            candidate_path: str,
            tokenizer: PreTrainedTokenizer,
            config: DictConfig,
            processor: Optional[ProcessorMixin] = None,
    ):
        if not isinstance(data_files, (List, ListConfig)):
            data_files = [data_files]

        self.data_files = copy.deepcopy(data_files)
        self.original_data_files = copy.deepcopy(data_files)  # use for resume
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config

        self.cache_dir = os.path.expanduser(config.get("cache_dir", "~/.cache/verl/rlhf"))
        self.prompt_key = config.get("prompt_key", "prompt")
        self.image_key = config.get("image_key", "images")
        self.video_key = config.get("video_key", "videos")
        self.max_prompt_length = config.get("max_prompt_length", 1024)

        self.return_raw_chat = config.get("return_raw_chat", False)
        self.truncation = config.get("truncation", "error")
        self.filter_overlong_prompts = config.get("filter_overlong_prompts", True)

        self.num_workers = config.get("filter_overlong_prompts_workers", max(1, os.cpu_count() // 4))
        self.num_workers = min(self.num_workers, os.cpu_count())

        # whether to store the dataset in state_dict()
        # default not store
        self.serialize_dataset = False
        # self._download()
        self._read_files_and_tokenize()

        # load related data
        with open(config.oven_id2path_path, 'r') as f:
            oven_id2path = json.load(f)

        with open(candidate_path, 'r') as f:
            self.candidate_results = json.load(f)

        with open(config.kb_file, 'r') as f:
            kb = json.load(f)
        self.kb_dict = {_['url']: _ for _ in kb}

        # deal with duplicate candidate
        for data_name, curr_cand in self.candidate_results.items():
            in_set = []
            update_cand = []
            for a_cand, _ in curr_cand:
                if a_cand in in_set:
                    continue
                else:
                    in_set.append(a_cand)
                    update_cand.append([a_cand, _])
            self.candidate_results[data_name] = update_cand

        # deal with missing kb
        for data_name, curr_cand in self.candidate_results.items():
            update_cand = []
            for a_cand, _ in curr_cand:
                if a_cand in self.kb_dict.keys():
                    update_cand.append([a_cand, _])
            self.candidate_results[data_name] = update_cand

        self.candidate_topk = config.run_config.candidate_topk

        annotation = []
        for item in tqdm(self.dataframe, desc='initialize dataset'):
            flag = True
            img_path = oven_id2path[item['dataset_image_ids']]
            img_path = os.path.join('data/source', img_path)

            if not os.path.exists(img_path):
                flag = False

            # # for testing, repeat image 5 times
            item['image_path'] = img_path
            item['question_id'] = item['data_id']

            curr_id = item['data_id']

            candidates = [[item['wikipedia_url'], 1.0]]
            # for debug
            # candidates = self.candidate_results[curr_id][:self.candidate_topk]
            # candidates_url = [_[0] for _ in candidates]
            # if item['wikipedia_url'] not in candidates_url and (not config.run_config.include_none_above):
            #     # mimic random
            #     candidates[-1] = [item['wikipedia_url'], 1.0]

            curr_out = item.copy()
            curr_out['candidate'] = candidates
            curr_out['candidate_all'] = self.candidate_results[curr_id][:50]
            curr_out['tuple_data_id'] = curr_id

            if flag:
                annotation.append(curr_out)
            else:
                continue

        # sample training data
        self.data_ratio = config.run_config.data_ratio
        num_data_used = int(len(annotation) * self.data_ratio)
        random.shuffle(annotation)
        annotation = annotation[:num_data_used]

        self.use_kb_image = config.run_config.use_kb_image
        self.additional_cand_text = config.run_config.additional_cand_text
        self.prompt_type = config.run_config.prompt_type
        self.include_none_above = config.run_config.include_none_above

        annotation = self.filter_out_too_long_prompts(annotation)
        self.annotation = annotation

        print(f'Finally obtain {len(self.annotation)} samples')
        # debug_point()
        # for _ in range(self.__len__()):
        #     self.__getitem__(_)

        return

    def _download(self, use_origin_parquet=False):
        from verl.utils.fs import copy_to_local

        data_files = self.data_files if not use_origin_parquet else self.original_data_files
        for i, parquet_file in enumerate(data_files):
            self.data_files[i] = copy_to_local(src=parquet_file, cache_dir=self.cache_dir)

    def _read_files_and_tokenize(self):
        dataframes = []
        for parquet_file in self.data_files:
            # read parquet files and cache
            file_extension = os.path.splitext(parquet_file)[1]
            if file_extension == '.parquet':
                dataframe = datasets.load_dataset("parquet", data_files=parquet_file)["train"]
            elif file_extension == '.json':
                dataframe = datasets.load_dataset("json", data_files=parquet_file)["train"]
            else:
                raise NotImplementedError
            dataframes.append(dataframe)
        self.dataframe: datasets.Dataset = datasets.concatenate_datasets(dataframes)

        print(f"dataset len: {len(self.dataframe)}")

    def filter_out_too_long_prompts(self, annotation):
        filtered_annotation = []
        for example in tqdm(annotation):
            _, row_prompt, _ = self.make_message(example)
            if len(row_prompt) <= self.max_prompt_length:
                filtered_annotation.append(example)

        print(f"filter dataset len: {len(filtered_annotation)}")
        return filtered_annotation

    def resume_dataset_state(self):
        self.serialize_dataset = not hasattr(self, "original_data_files")
        # resume dataframe if not it's serialized in data.pt
        if not self.serialize_dataset:
            self._download(use_origin_parquet=True)  # download and resume from original parquet files
            self._read_files_and_tokenize()
        else:
            print(r"old dataloader ckpt file is used, please train from scratch for better ckpt performance")

    def __len__(self):
        # if len(self.annotation) > 3200:
        #     return len(self.annotation) - 3200
        return len(self.annotation)

    def make_message(self, example):
        image_path = []

        # format conversation
        gt_url = example['wikipedia_url']

        # candidate part
        cand_url, cand_score = zip(*example['candidate'])
        cand_url_all, _ = zip(*example['candidate_all'])

        cand_kb = [self.kb_dict[_] for _ in cand_url]
        candidate_content_message = [{
            "type": "text",
            "text": 'Here are some articles:\n'
        }]

        if self.additional_cand_text:
            one_cand_format = '[ARTICLE{count}]: {title}.\n{intro}{cand_text}\n'
        else:
            one_cand_format = '[ARTICLE{count}]: {cand_text}\n'

        gt_in_cand = False
        for count, curr_cand in enumerate(cand_kb):
            if str(count) not in example['ret'].keys():
                continue

            if curr_cand['url'] == gt_url:
                gt_in_cand = True

            cand_text = example['ret'][str(count)]

            if self.additional_cand_text:
                if 'KB_text' in curr_cand.keys():
                    intro_part = truncate_words(curr_cand['KB_text'], 80)
                else:
                    intro_part = truncate_words(curr_cand['section_texts'][0], 80)

                if f"{curr_cand['title']} " == intro_part[:len(f"{curr_cand['title']} ")]:
                    intro_part = intro_part[len(f"{curr_cand['title']} "):]
                if intro_part[:-len(' ...')] in cand_text:
                    curr_text = one_cand_format.format(count=count, title=curr_cand['title'], intro='',
                                                       cand_text=cand_text)
                else:
                    curr_text = one_cand_format.format(count=count, title=curr_cand['title'], intro=f'{intro_part}\n',
                                                       cand_text=cand_text)
            else:
                curr_text = one_cand_format.format(count=count, cand_text=cand_text)

            curr_img = None
            for curr_i in curr_cand['image_urls']:
                if curr_i is None or 'http' in curr_i:
                    continue
                else:
                    curr_img = curr_i
                    break

            candidate_content_message.append({
                "type": "text",
                "text": curr_text
            })

            if (curr_img is not None) and self.use_kb_image:
                candidate_content_message.append({
                    "type": "image",
                })
                image_path.append(curr_img)

        # query part
        query_text = f"Here is a question:\n{example['question']}\n"

        query_content_message = [
            {"type": "text",
             "text": query_text},
            {"type": "image"},
        ]
        image_path.append(example['image_path'])

        if self.prompt_type == 'normal':
            instruction_text = "Given the articles, the question, and the image, first analyze the details in the image and " \
                               "compare them with the descriptions in each article. Describe the reasoning process in the <think> " \
                               "</think> tags, explicitly verifying how well each article's content aligns with the visual details " \
                               "in the image. Then, analyse the information provided in articles carefully and answer " \
                               "the question in <answer> </answer> tags."
        elif self.prompt_type == 'evidence':
            instruction_text = "Given the articles, the question, and the image, first analyze the details in the image and " \
                               "compare them with the descriptions in each article. Describe the reasoning process in the <think> " \
                               "</think> tags, explicitly verifying how well each article's content aligns with the visual details " \
                               "in the image. Then, carefully analyze the material to answer the question. " \
                               "Provide the supporting information from the material within the <evidence> </evidence> tags, " \
                               "and output the answer within the <answer> </answer> tags. (e.g. <think> your thinking </think> <evidence> your evidence </evidence> <answer> your answer </answer>)"

        else:
            raise NotImplementedError

        if self.include_none_above:
            instruction_text += "If the document does not provide sufficient " \
                                "information, output 'Not Answerable' (e.g. <answer> Not Answerable </answer>)"

        instruction_context_message = [
            {"type": "text",
             "text": instruction_text},
        ]

        final_content_message = [
            {"role": "user",
             "content": candidate_content_message + query_content_message + instruction_context_message
             },
        ]

        if gt_in_cand:
            gt_ans = example['answer']
        else:
            gt_ans = 'Not Answerable'

        ################################

        ## just for notification
        messages = final_content_message
        row_dict = {
            'data_source': 'infoseek',
            'ability': 'KIVQA',
            'reward_model': {
                "ground_truth": gt_ans,
            },
            'extra_info': {
                'index': example['tuple_data_id'],
                'raw_problem': example['question'],
                'gt_url': gt_url,
                'split': None
            },
            '__index_level_0__': example['tuple_data_id']
        }

        if self.return_raw_chat:
            row_dict["raw_prompt"] = messages

        if self.prompt_type == 'evidence':
            row_dict['extra_info']['all_material'] = '\n'.join(
                [_["text"] for _ in candidate_content_message if _['type'] == 'text'])

        raw_prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

        return image_path, raw_prompt, row_dict

    def __getitem__(self, item):
        """
        Note that we also return the raw_input_ids so that it can be combined with other chat template
        """
        # if len(self.annotation) > 3200:
        #     example: dict = self.annotation[item + 3200]
        # else:
        #     example: dict = self.annotation[item]

        example: dict = self.annotation[item]

        # debug_point()
        # # todo build up message
        image_path, raw_prompt, row_dict = self.make_message(example)

        assert self.processor is not None
        multi_modal_data = {}

        images = None
        if len(image_path) > 0:
            images = [process_image_kivqa(image) for image in image_path]
            # if self.image_key in row_dict:
            #     images = [process_image(image) for image in row_dict.pop(self.image_key)]
            multi_modal_data["image"] = images

        model_inputs = self.processor(text=[raw_prompt], images=images, return_tensors="pt")

        input_ids = model_inputs.pop("input_ids")
        attention_mask = model_inputs.pop("attention_mask")

        if "second_per_grid_ts" in model_inputs:
            model_inputs.pop("second_per_grid_ts")

        # There's a trap here, multi_modal_inputs has to be a dict, not BatchFeature
        row_dict["multi_modal_data"] = multi_modal_data
        row_dict["multi_modal_inputs"] = dict(model_inputs)

        # second_per_grid_ts isn't used for training, just for mrope
        row_dict["multi_modal_inputs"].pop("second_per_grid_ts", None)

        input_ids, attention_mask = verl_F.postprocess_data(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=self.max_prompt_length,
            pad_token_id=self.tokenizer.pad_token_id,
            left_pad=True,
            truncation=self.truncation,
        )

        if self.processor is not None and self.processor.image_processor.__class__.__name__ == "Qwen2VLImageProcessor":
            from verl.models.transformers.qwen2_vl import get_rope_index

            position_ids = [
                get_rope_index(
                    self.processor,
                    input_ids=input_ids[0],
                    image_grid_thw=model_inputs.get("image_grid_thw"),
                    video_grid_thw=model_inputs.get("video_grid_thw"),
                    second_per_grid_ts=model_inputs.get("second_per_grid_ts"),
                    attention_mask=attention_mask[0],
                )
            ]  # (1, 3, seq_len)

        else:
            position_ids = compute_position_id_with_mask(attention_mask)

        row_dict["input_ids"] = input_ids[0]
        row_dict["attention_mask"] = attention_mask[0]
        row_dict["position_ids"] = position_ids[0]

        raw_prompt_ids = self.tokenizer.encode(raw_prompt, add_special_tokens=False)
        if len(raw_prompt_ids) > self.max_prompt_length:
            if self.truncation == "left":
                raw_prompt_ids = raw_prompt_ids[-self.max_prompt_length:]
            elif self.truncation == "right":
                raw_prompt_ids = raw_prompt_ids[: self.max_prompt_length]
            elif self.truncation == "error":
                raise RuntimeError(f"Prompt length {len(raw_prompt_ids)} is longer than {self.max_prompt_length}.")

        row_dict["raw_prompt_ids"] = raw_prompt_ids
        # encode prompts without chat template

        # add index for each prompt
        index = row_dict.get("extra_info", {}).get("index", 0)
        row_dict["index"] = index

        return row_dict

    def __getstate__(self):
        if not self.serialize_dataset:
            state = self.__dict__.copy()

            if "dataframe" in state:
                del state["dataframe"]
            return state

        return self.__dict__.copy()


class KIVQACurriculumNoGtDatasetV2(Dataset):
    """
    We assume the dataset contains a column that contains prompts and other information
    """

    def __init__(
            self,
            data_files: Union[str, List[str]],
            candidate_path: str,
            tokenizer: PreTrainedTokenizer,
            config: DictConfig,
            processor: Optional[ProcessorMixin] = None,
            include_none_above=False,
            init_difficulty_level=1
    ):
        if not isinstance(data_files, (List, ListConfig)):
            data_files = [data_files]

        # debug_point()

        self.include_none_above = include_none_above
        self.shuffle_candidate = config.run_config.get("shuffle_candidate", False)
        self.curr_num_candidate = init_difficulty_level
        self.candidate_topk = config.run_config.candidate_topk

        self.data_files = copy.deepcopy(data_files)
        self.original_data_files = copy.deepcopy(data_files)  # use for resume
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config

        self.cache_dir = os.path.expanduser(config.get("cache_dir", "~/.cache/verl/rlhf"))
        self.prompt_key = config.get("prompt_key", "prompt")
        self.image_key = config.get("image_key", "images")
        self.video_key = config.get("video_key", "videos")
        self.max_prompt_length = config.get("max_prompt_length", 1024)

        self.return_raw_chat = config.get("return_raw_chat", False)
        self.truncation = config.get("truncation", "error")
        self.filter_overlong_prompts = config.get("filter_overlong_prompts", True)

        self.num_workers = config.get("filter_overlong_prompts_workers", max(1, os.cpu_count() // 4))
        self.num_workers = min(self.num_workers, os.cpu_count())

        # whether to store the dataset in state_dict()
        # default not store
        self.serialize_dataset = False
        # self._download()
        self._read_files_and_tokenize()

        # load related data
        with open(config.oven_id2path_path, 'r') as f:
            oven_id2path = json.load(f)

        with open(candidate_path, 'r') as f:
            self.candidate_results = json.load(f)

        with open(config.kb_file, 'r') as f:
            kb = json.load(f)
        self.kb_dict = {_['url']: _ for _ in kb}

        # deal with duplicate candidate
        for data_name, curr_cand in self.candidate_results.items():
            in_set = []
            update_cand = []
            for a_cand, _ in curr_cand:
                if a_cand in in_set:
                    continue
                else:
                    in_set.append(a_cand)
                    update_cand.append([a_cand, _])
            self.candidate_results[data_name] = update_cand

        # deal with missing kb
        for data_name, curr_cand in self.candidate_results.items():
            update_cand = []
            for a_cand, _ in curr_cand:
                if a_cand in self.kb_dict.keys():
                    update_cand.append([a_cand, _])
            self.candidate_results[data_name] = update_cand

        print('initialize dataset')

        annotation = []
        for dummy_count, item in enumerate(self.dataframe):
            flag = True
            img_path = oven_id2path[item['dataset_image_ids']]
            img_path = os.path.join('data/source', img_path)

            if not os.path.exists(img_path):
                flag = False

            # # for testing, repeat image 5 times
            item['image_path'] = img_path
            item['question_id'] = item['data_id']

            curr_id = item['data_id']
            # for debug
            # candidates = self.candidate_results['infoseek_val_00000000'][:self.candidate_topk]
            candidates = self.candidate_results[curr_id][:self.candidate_topk]

            curr_out = item.copy()
            curr_out['candidate'] = candidates
            curr_out['tuple_data_id'] = curr_id

            if flag:
                annotation.append(curr_out)
            else:
                continue

        print('dataset initialized')

        # sample training data
        self.data_ratio = config.run_config.data_ratio
        num_data_used = int(len(annotation) * self.data_ratio)
        random.shuffle(annotation)
        annotation = annotation[:num_data_used]

        self.use_kb_image = config.run_config.use_kb_image
        self.additional_cand_text = config.run_config.additional_cand_text
        self.prompt_type = config.run_config.prompt_type

        annotation = self.filter_out_too_long_prompts(annotation)
        self.annotation = annotation

        print(f'Finally obtain {len(self.annotation)} samples')

        return

    def _download(self, use_origin_parquet=False):
        from verl.utils.fs import copy_to_local

        data_files = self.data_files if not use_origin_parquet else self.original_data_files
        for i, parquet_file in enumerate(data_files):
            self.data_files[i] = copy_to_local(src=parquet_file, cache_dir=self.cache_dir)

    def _read_files_and_tokenize(self):
        dataframes = []
        for parquet_file in self.data_files:
            # read parquet files and cache
            file_extension = os.path.splitext(parquet_file)[1]
            if file_extension == '.parquet':
                dataframe = datasets.load_dataset("parquet", data_files=parquet_file)["train"]
            elif file_extension == '.json':
                dataframe = datasets.load_dataset("json", data_files=parquet_file)["train"]
            else:
                raise NotImplementedError
            dataframes.append(dataframe)
        self.dataframe: datasets.Dataset = datasets.concatenate_datasets(dataframes)

        print(f"dataset len: {len(self.dataframe)}")

    def filter_out_too_long_prompts(self, annotation):
        filtered_annotation = []
        for example in tqdm(annotation):
            _, row_prompt, _ = self.make_message(example)
            if len(row_prompt) <= self.max_prompt_length:
                filtered_annotation.append(example)

        print(f"filter dataset len: {len(filtered_annotation)}")
        return filtered_annotation

    def resume_dataset_state(self):
        self.serialize_dataset = not hasattr(self, "original_data_files")
        # resume dataframe if not it's serialized in data.pt
        if not self.serialize_dataset:
            self._download(use_origin_parquet=True)  # download and resume from original parquet files
            self._read_files_and_tokenize()
        else:
            print(r"old dataloader ckpt file is used, please train from scratch for better ckpt performance")

    def __len__(self):
        # if len(self.annotation) > 3200:
        #     return len(self.annotation) - 3200
        return len(self.annotation)

    def make_message(self, example):
        image_path = []

        # format conversation
        gt_url = example['wikipedia_url']

        # candidate part
        cand_url, cand_score = zip(*example['candidate'])

        cand_kb = [self.kb_dict[_] for _ in cand_url]
        candidate_content_message = [{
            "type": "text",
            "text": 'Here are some articles:\n'
        }]

        if self.additional_cand_text:
            one_cand_format = '[ARTICLE{count}]: {title}.\n{intro}{cand_text}\n'
        else:
            one_cand_format = '[ARTICLE{count}]: {cand_text}\n'

        gt_in_cand = False
        for count, curr_cand in enumerate(cand_kb):
            if str(count) not in example['ret'].keys():
                continue

            if curr_cand['url'] == gt_url:
                gt_in_cand = True
                cand_text = example['ret']['gt_url']
            else:
                cand_text = example['ret'][str(count)]

            if self.additional_cand_text:
                if 'KB_text' in curr_cand.keys():
                    intro_part = truncate_words(curr_cand['KB_text'], 80)
                else:
                    intro_part = truncate_words(curr_cand['section_texts'][0], 80)

                if f"{curr_cand['title']} " == intro_part[:len(f"{curr_cand['title']} ")]:
                    intro_part = intro_part[len(f"{curr_cand['title']} "):]
                if intro_part[:-len(' ...')] in cand_text:
                    curr_text = one_cand_format.format(count=count, title=curr_cand['title'], intro='',
                                                       cand_text=cand_text)
                else:
                    curr_text = one_cand_format.format(count=count, title=curr_cand['title'],
                                                       intro=f'{intro_part}\n',
                                                       cand_text=cand_text)
            else:
                curr_text = one_cand_format.format(count=count, cand_text=cand_text)

            curr_img = None
            for curr_i in curr_cand['image_urls']:
                if curr_i is None or 'http' in curr_i:
                    continue
                else:
                    curr_img = curr_i
                    break

            candidate_content_message.append({
                "type": "text",
                "text": curr_text
            })

            if (curr_img is not None) and self.use_kb_image:
                candidate_content_message.append({
                    "type": "image",
                })
                image_path.append(curr_img)

        # query part
        query_text = f"Here is a question:\n{example['question']}\n"

        query_content_message = [
            {"type": "text",
             "text": query_text},
            {"type": "image"},
        ]
        image_path.append(example['image_path'])

        if self.prompt_type == 'normal':
            instruction_text = "Given the articles, the question, and the image, first analyze the details in the image and " \
                               "compare them with the descriptions in each article. Describe the reasoning process in the <think> " \
                               "</think> tags, explicitly verifying how well each article's content aligns with the visual details " \
                               "in the image. Then, analyse the information provided in articles carefully and answer " \
                               "the question in <answer> </answer> tags."
        elif self.prompt_type == 'evidence':
            instruction_text = "Given the articles, the question, and the image, first analyze the details in the image and " \
                               "compare them with the descriptions in each article. Describe the reasoning process in the <think> " \
                               "</think> tags, explicitly verifying how well each article's content aligns with the visual details " \
                               "in the image. Then, carefully analyze the material to answer the question. " \
                               "Provide the supporting information from the material within the <evidence> </evidence> tags, " \
                               "and output the answer within the <answer> </answer> tags. (e.g. <think> your thinking </think> <evidence> your evidence </evidence> <answer> your answer </answer>)"

        else:
            raise NotImplementedError


        instruction_context_message = [
            {"type": "text",
             "text": instruction_text},
        ]

        final_content_message = [
            {"role": "user",
             "content": candidate_content_message + query_content_message + instruction_context_message
             },
        ]

        gt_ans = example['answer']

        ################################

        ## just for notification
        messages = final_content_message
        row_dict = {
            'data_source': 'infoseek',
            'ability': 'KIVQA',
            'reward_model': {
                "ground_truth": gt_ans,
            },
            'extra_info': {
                'index': example['tuple_data_id'],
                'raw_problem': example['question'],
                'gt_url': gt_url,
                'split': None
            },
            '__index_level_0__': example['tuple_data_id']
        }

        if self.return_raw_chat:
            row_dict["raw_prompt"] = messages

        if self.prompt_type == 'evidence':
            row_dict['extra_info']['all_material'] = '\n'.join(
                [_["text"] for _ in candidate_content_message if _['type'] == 'text'])

        raw_prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

        return image_path, raw_prompt, row_dict

    def __getitem__(self, item):
        """
        Note that we also return the raw_input_ids so that it can be combined with other chat template
        """
        # debug_point()
        # example: dict = self.annotation[item]

        # debug_point()
        example: dict = self.annotation[item]
        new_example = example.copy()
        new_example['candidate'] = new_example['candidate'][:self.curr_num_candidate]
        if not self.include_none_above:
            # 考虑在没有gt的情况置入gt
            candidates_url = [_[0] for _ in new_example['candidate']]
            gt_url = example['wikipedia_url']
            if gt_url not in candidates_url:
                dummy_idx = item % self.curr_num_candidate
                new_example['candidate'][dummy_idx] = [example['wikipedia_url'], 1.0]

        # # todo build up message
        image_path, raw_prompt, row_dict = self.make_message(new_example)

        assert self.processor is not None
        multi_modal_data = {}

        images = None
        if len(image_path) > 0:
            images = [process_image_kivqa(image) for image in image_path]
            # if self.image_key in row_dict:
            #     images = [process_image(image) for image in row_dict.pop(self.image_key)]
            multi_modal_data["image"] = images

        model_inputs = self.processor(text=[raw_prompt], images=images, return_tensors="pt")

        input_ids = model_inputs.pop("input_ids")
        attention_mask = model_inputs.pop("attention_mask")

        if "second_per_grid_ts" in model_inputs:
            model_inputs.pop("second_per_grid_ts")

        # There's a trap here, multi_modal_inputs has to be a dict, not BatchFeature
        row_dict["multi_modal_data"] = multi_modal_data
        row_dict["multi_modal_inputs"] = dict(model_inputs)

        # second_per_grid_ts isn't used for training, just for mrope
        row_dict["multi_modal_inputs"].pop("second_per_grid_ts", None)

        input_ids, attention_mask = verl_F.postprocess_data(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=self.max_prompt_length,
            pad_token_id=self.tokenizer.pad_token_id,
            left_pad=True,
            truncation=self.truncation,
        )

        if self.processor is not None and self.processor.image_processor.__class__.__name__ == "Qwen2VLImageProcessor":
            from verl.models.transformers.qwen2_vl import get_rope_index

            position_ids = [
                get_rope_index(
                    self.processor,
                    input_ids=input_ids[0],
                    image_grid_thw=model_inputs.get("image_grid_thw"),
                    video_grid_thw=model_inputs.get("video_grid_thw"),
                    second_per_grid_ts=model_inputs.get("second_per_grid_ts"),
                    attention_mask=attention_mask[0],
                )
            ]  # (1, 3, seq_len)

        else:
            position_ids = compute_position_id_with_mask(attention_mask)

        row_dict["input_ids"] = input_ids[0]
        row_dict["attention_mask"] = attention_mask[0]
        row_dict["position_ids"] = position_ids[0]

        raw_prompt_ids = self.tokenizer.encode(raw_prompt, add_special_tokens=False)
        if len(raw_prompt_ids) > self.max_prompt_length:
            if self.truncation == "left":
                raw_prompt_ids = raw_prompt_ids[-self.max_prompt_length:]
            elif self.truncation == "right":
                raw_prompt_ids = raw_prompt_ids[: self.max_prompt_length]
            elif self.truncation == "error":
                raise RuntimeError(f"Prompt length {len(raw_prompt_ids)} is longer than {self.max_prompt_length}.")

        row_dict["raw_prompt_ids"] = raw_prompt_ids
        # encode prompts without chat template

        # add index for each prompt
        index = row_dict.get("extra_info", {}).get("index", 0)
        row_dict["index"] = index

        return row_dict

    def __getstate__(self):
        if not self.serialize_dataset:
            state = self.__dict__.copy()

            if "dataframe" in state:
                del state["dataframe"]
            return state

        return self.__dict__.copy()


class KIVQACurriculumNoGtDatasetV3(Dataset):
    """
    We assume the dataset contains a column that contains prompts and other information
    添加EVQA支持
    """

    def __init__(
            self,
            data_files: Union[str, List[str]],
            candidate_path: str,
            tokenizer: PreTrainedTokenizer,
            config: DictConfig,
            processor: Optional[ProcessorMixin] = None,
            include_none_above=False,
            init_difficulty_level=1
    ):
        if not isinstance(data_files, (List, ListConfig)):
            data_files = [data_files]

        self.include_none_above = include_none_above
        self.shuffle_candidate = config.run_config.get("shuffle_candidate", False)
        self.curr_num_candidate = init_difficulty_level
        self.candidate_topk = config.run_config.candidate_topk

        self.data_files = copy.deepcopy(data_files)
        self.original_data_files = copy.deepcopy(data_files)  # use for resume
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config

        self.cache_dir = os.path.expanduser(config.get("cache_dir", "~/.cache/verl/rlhf"))
        self.prompt_key = config.get("prompt_key", "prompt")
        self.image_key = config.get("image_key", "images")
        self.video_key = config.get("video_key", "videos")
        self.max_prompt_length = config.get("max_prompt_length", 1024)

        self.return_raw_chat = config.get("return_raw_chat", False)
        self.truncation = config.get("truncation", "error")
        self.filter_overlong_prompts = config.get("filter_overlong_prompts", True)

        self.num_workers = config.get("filter_overlong_prompts_workers", max(1, os.cpu_count() // 4))
        self.num_workers = min(self.num_workers, os.cpu_count())

        # whether to store the dataset in state_dict()
        # default not store
        self.serialize_dataset = False
        # self._download()

        # todo 这个函数出了点问题把它换掉看看能不能行
        # self._read_files_and_tokenize()
        with open(config["train_files"], 'r') as f:
            self.dataframe = json.load(f)

        # load related data
        with open(config.oven_id2path_path, 'r') as f:
            oven_id2path = json.load(f)

        with open(candidate_path, 'r') as f:
            self.candidate_results = json.load(f)

        with open(config.kb_file, 'r') as f:
            kb = json.load(f)
        self.kb_dict = {_['url']: _ for _ in kb}

        # deal with duplicate candidate
        for data_name, curr_cand in self.candidate_results.items():
            in_set = []
            update_cand = []
            for a_cand, _ in curr_cand:
                if a_cand in in_set:
                    continue
                else:
                    in_set.append(a_cand)
                    update_cand.append([a_cand, _])
            self.candidate_results[data_name] = update_cand

        # deal with missing kb
        for data_name, curr_cand in self.candidate_results.items():
            update_cand = []
            for a_cand, _ in curr_cand:
                if a_cand in self.kb_dict.keys():
                    update_cand.append([a_cand, _])
            self.candidate_results[data_name] = update_cand

        print('initialize dataset')

        annotation = []
        for dummy_count, item in enumerate(self.dataframe):
            flag = True

            if 'dataset_image_path' in item.keys():
                img_path = item['dataset_image_path']
            else:
                img_path = oven_id2path[item['dataset_image_ids']]
                img_path = os.path.join('data/source', img_path)

            if not os.path.exists(img_path):
                flag = False

            # # for testing, repeat image 5 times
            item['image_path'] = img_path
            item['question_id'] = item['data_id']

            curr_id = str(item['data_id'])
            # for debug
            # candidates = self.candidate_results['infoseek_val_00000000'][:self.candidate_topk]
            candidates = self.candidate_results[curr_id][:self.candidate_topk]

            curr_out = item.copy()
            curr_out['candidate'] = candidates
            curr_out['tuple_data_id'] = curr_id

            if flag:
                annotation.append(curr_out)
            else:
                continue

        print('dataset initialized')

        # sample training data
        self.data_ratio = config.run_config.data_ratio
        num_data_used = int(len(annotation) * self.data_ratio)
        random.shuffle(annotation)
        annotation = annotation[:num_data_used]

        self.use_kb_image = config.run_config.use_kb_image
        self.additional_cand_text = config.run_config.additional_cand_text
        self.prompt_type = config.run_config.prompt_type

        annotation = self.filter_out_too_long_prompts(annotation)
        self.annotation = annotation

        print(f'Finally obtain {len(self.annotation)} samples')

        return

    def _download(self, use_origin_parquet=False):
        from verl.utils.fs import copy_to_local

        data_files = self.data_files if not use_origin_parquet else self.original_data_files
        for i, parquet_file in enumerate(data_files):
            self.data_files[i] = copy_to_local(src=parquet_file, cache_dir=self.cache_dir)

    def _read_files_and_tokenize(self):
        dataframes = []
        # debug_point()
        for parquet_file in self.data_files:
            # read parquet files and cache
            file_extension = os.path.splitext(parquet_file)[1]
            if file_extension == '.parquet':
                dataframe = datasets.load_dataset("parquet", data_files=parquet_file)["train"]
            elif file_extension == '.json':
                dataframe = datasets.load_dataset("json", data_files=parquet_file)["train"]
            else:
                raise NotImplementedError
            dataframes.append(dataframe)
        self.dataframe: datasets.Dataset = datasets.concatenate_datasets(dataframes)

        print(f"dataset len: {len(self.dataframe)}")

    def filter_out_too_long_prompts(self, annotation):
        filtered_annotation = []
        for example in tqdm(annotation):
            _, row_prompt, _ = self.make_message(example)
            if len(row_prompt) <= self.max_prompt_length:
                filtered_annotation.append(example)

        print(f"filter dataset len: {len(filtered_annotation)}")
        return filtered_annotation

    def resume_dataset_state(self):
        self.serialize_dataset = not hasattr(self, "original_data_files")
        # resume dataframe if not it's serialized in data.pt
        if not self.serialize_dataset:
            self._download(use_origin_parquet=True)  # download and resume from original parquet files
            self._read_files_and_tokenize()
        else:
            print(r"old dataloader ckpt file is used, please train from scratch for better ckpt performance")

    def __len__(self):
        # if len(self.annotation) > 3200:
        #     return len(self.annotation) - 3200
        return len(self.annotation)

    def make_message(self, example):
        image_path = []
        # debug_point()

        # format conversation
        gt_url = example['wikipedia_url']

        # candidate part
        cand_url, cand_score = zip(*example['candidate'])

        cand_kb = [self.kb_dict[_] for _ in cand_url]
        candidate_content_message = [{
            "type": "text",
            "text": 'Here are some articles:\n'
        }]

        if self.additional_cand_text:
            one_cand_format = '[ARTICLE{count}]: {title}.\n{intro}{cand_text}\n'
        else:
            one_cand_format = '[ARTICLE{count}]: {cand_text}\n'

        gt_in_cand = False
        for count, curr_cand in enumerate(cand_kb):
            if str(count) not in example['ret'].keys():
                continue

            if curr_cand['url'] == gt_url:
                gt_in_cand = True
                cand_text = example['ret']['gt_url']
            else:
                cand_text = example['ret'][str(count)]

            if self.additional_cand_text:
                if 'KB_text' in curr_cand.keys():
                    intro_part = truncate_words(curr_cand['KB_text'], 80)
                else:
                    intro_part = truncate_words(curr_cand['section_texts'][0], 80)

                if f"{curr_cand['title']} " == intro_part[:len(f"{curr_cand['title']} ")]:
                    intro_part = intro_part[len(f"{curr_cand['title']} "):]
                if intro_part[:-len(' ...')] in cand_text:
                    curr_text = one_cand_format.format(count=count, title=curr_cand['title'], intro='',
                                                       cand_text=cand_text)
                else:
                    curr_text = one_cand_format.format(count=count, title=curr_cand['title'],
                                                       intro=f'{intro_part}\n',
                                                       cand_text=cand_text)
            else:
                curr_text = one_cand_format.format(count=count, cand_text=cand_text)

            curr_img = None
            for curr_i in curr_cand['image_urls']:
                if curr_i is None or 'http' in curr_i:
                    continue
                else:
                    curr_img = curr_i
                    break

            candidate_content_message.append({
                "type": "text",
                "text": curr_text
            })

            if (curr_img is not None) and self.use_kb_image:
                candidate_content_message.append({
                    "type": "image",
                })
                image_path.append(curr_img)

        # query part
        query_text = f"Here is a question:\n{example['question']}\n"

        query_content_message = [
            {"type": "text",
             "text": query_text},
            {"type": "image"},
        ]
        image_path.append(example['image_path'])

        if self.prompt_type == 'normal':
            instruction_text = "Given the articles, the question, and the image, first analyze the details in the image and " \
                               "compare them with the descriptions in each article. Describe the reasoning process in the <think> " \
                               "</think> tags, explicitly verifying how well each article's content aligns with the visual details " \
                               "in the image. Then, analyse the information provided in articles carefully and answer " \
                               "the question in <answer> </answer> tags."
        elif self.prompt_type == 'evidence':
            instruction_text = "Given the articles, the question, and the image, first analyze the details in the image and " \
                               "compare them with the descriptions in each article. Describe the reasoning process in the <think> " \
                               "</think> tags, explicitly verifying how well each article's content aligns with the visual details " \
                               "in the image. Then, carefully analyze the material to answer the question. " \
                               "Provide the supporting information from the material within the <evidence> </evidence> tags, " \
                               "and output the answer within the <answer> </answer> tags. (e.g. <think> your thinking </think> <evidence> your evidence </evidence> <answer> your answer </answer>)"

        else:
            raise NotImplementedError


        instruction_context_message = [
            {"type": "text",
             "text": instruction_text},
        ]

        final_content_message = [
            {"role": "user",
             "content": candidate_content_message + query_content_message + instruction_context_message
             },
        ]

        # debug_point()
        gt_ans = example['answer'].split('|')[0].split('&&')[0]

        ################################

        ## just for notification
        messages = final_content_message
        row_dict = {
            'data_source': 'infoseek',
            'ability': 'KIVQA',
            'reward_model': {
                "ground_truth": gt_ans,
            },
            'extra_info': {
                'index': example['tuple_data_id'],
                'raw_problem': example['question'],
                'gt_url': gt_url,
                'split': None
            },
            '__index_level_0__': example['tuple_data_id']
        }

        if self.return_raw_chat:
            row_dict["raw_prompt"] = messages

        if self.prompt_type == 'evidence':
            row_dict['extra_info']['all_material'] = '\n'.join(
                [_["text"] for _ in candidate_content_message if _['type'] == 'text'])

        raw_prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

        return image_path, raw_prompt, row_dict

    def __getitem__(self, item):
        """
        Note that we also return the raw_input_ids so that it can be combined with other chat template
        """
        # debug_point()
        # example: dict = self.annotation[item]

        example: dict = self.annotation[item]
        new_example = example.copy()
        new_example['candidate'] = new_example['candidate'][:self.curr_num_candidate]
        if not self.include_none_above:
            # 考虑在没有gt的情况置入gt
            candidates_url = [_[0] for _ in new_example['candidate']]
            gt_url = example['wikipedia_url']
            if gt_url not in candidates_url:
                dummy_idx = item % self.curr_num_candidate
                new_example['candidate'][dummy_idx] = [example['wikipedia_url'], 1.0]

        # # todo build up message
        image_path, raw_prompt, row_dict = self.make_message(new_example)

        assert self.processor is not None
        multi_modal_data = {}

        images = None
        if len(image_path) > 0:
            images = [process_image_kivqa(image) for image in image_path]
            # if self.image_key in row_dict:
            #     images = [process_image(image) for image in row_dict.pop(self.image_key)]
            multi_modal_data["image"] = images

        model_inputs = self.processor(text=[raw_prompt], images=images, return_tensors="pt")

        input_ids = model_inputs.pop("input_ids")
        attention_mask = model_inputs.pop("attention_mask")

        if "second_per_grid_ts" in model_inputs:
            model_inputs.pop("second_per_grid_ts")

        # There's a trap here, multi_modal_inputs has to be a dict, not BatchFeature
        row_dict["multi_modal_data"] = multi_modal_data
        row_dict["multi_modal_inputs"] = dict(model_inputs)

        # second_per_grid_ts isn't used for training, just for mrope
        row_dict["multi_modal_inputs"].pop("second_per_grid_ts", None)

        input_ids, attention_mask = verl_F.postprocess_data(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=self.max_prompt_length,
            pad_token_id=self.tokenizer.pad_token_id,
            left_pad=True,
            truncation=self.truncation,
        )

        if self.processor is not None and self.processor.image_processor.__class__.__name__ == "Qwen2VLImageProcessor":
            from verl.models.transformers.qwen2_vl import get_rope_index

            position_ids = [
                get_rope_index(
                    self.processor,
                    input_ids=input_ids[0],
                    image_grid_thw=model_inputs.get("image_grid_thw"),
                    video_grid_thw=model_inputs.get("video_grid_thw"),
                    second_per_grid_ts=model_inputs.get("second_per_grid_ts"),
                    attention_mask=attention_mask[0],
                )
            ]  # (1, 3, seq_len)

        else:
            position_ids = compute_position_id_with_mask(attention_mask)

        row_dict["input_ids"] = input_ids[0]
        row_dict["attention_mask"] = attention_mask[0]
        row_dict["position_ids"] = position_ids[0]

        raw_prompt_ids = self.tokenizer.encode(raw_prompt, add_special_tokens=False)
        if len(raw_prompt_ids) > self.max_prompt_length:
            if self.truncation == "left":
                raw_prompt_ids = raw_prompt_ids[-self.max_prompt_length:]
            elif self.truncation == "right":
                raw_prompt_ids = raw_prompt_ids[: self.max_prompt_length]
            elif self.truncation == "error":
                raise RuntimeError(f"Prompt length {len(raw_prompt_ids)} is longer than {self.max_prompt_length}.")

        row_dict["raw_prompt_ids"] = raw_prompt_ids
        # encode prompts without chat template

        # add index for each prompt
        index = row_dict.get("extra_info", {}).get("index", 0)
        row_dict["index"] = index

        return row_dict

    def __getstate__(self):
        if not self.serialize_dataset:
            state = self.__dict__.copy()

            if "dataframe" in state:
                del state["dataframe"]
            return state

        return self.__dict__.copy()


class KIVQACurriculumNoGtDatasetV4(Dataset):
    """
    We assume the dataset contains a column that contains prompts and other information
    添加EVQA支持
    额外整理获取candidate逻辑（适应新数据格式）
    """

    def __init__(
            self,
            data_files: Union[str, List[str]],
            candidate_path: str,
            tokenizer: PreTrainedTokenizer,
            config: DictConfig,
            processor: Optional[ProcessorMixin] = None,
            include_none_above=False,
            init_difficulty_level=1,
            sample_variance=0.01,
            acc_mean=0.5,
            epoch_data=1000
    ):
        if not isinstance(data_files, (List, ListConfig)):
            data_files = [data_files]

        self.include_none_above = include_none_above
        self.shuffle_candidate = config.run_config.get("shuffle_candidate", False)
        self.curr_num_candidate = init_difficulty_level
        self.candidate_topk = config.run_config.candidate_topk

        self.data_files = copy.deepcopy(data_files)
        self.original_data_files = copy.deepcopy(data_files)  # use for resume
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config

        self.cache_dir = os.path.expanduser(config.get("cache_dir", "~/.cache/verl/rlhf"))
        self.prompt_key = config.get("prompt_key", "prompt")
        self.image_key = config.get("image_key", "images")
        self.video_key = config.get("video_key", "videos")
        self.max_prompt_length = config.get("max_prompt_length", 1024)

        self.return_raw_chat = config.get("return_raw_chat", False)
        self.truncation = config.get("truncation", "error")
        self.filter_overlong_prompts = config.get("filter_overlong_prompts", True)

        self.num_workers = config.get("filter_overlong_prompts_workers", max(1, os.cpu_count() // 4))
        self.num_workers = min(self.num_workers, os.cpu_count())

        self.epoch_data = epoch_data
        self.sample_variance = sample_variance
        self.acc_mean = acc_mean
        self.short_answer_prompt = config.short_answer_prompt

        # whether to store the dataset in state_dict()
        # default not store
        self.serialize_dataset = False
        # self._download()

        # todo 这个函数出了点问题把它换掉看看能不能行
        # self._read_files_and_tokenize()
        with open(config["train_files"], 'r') as f:
            self.dataframe = json.load(f)

        # load related data
        with open(config.oven_id2path_path, 'r') as f:
            oven_id2path = json.load(f)

        # with open(candidate_path, 'r') as f:
        #     self.candidate_results = json.load(f)

        with open(config.kb_file, 'r') as f:
            kb = json.load(f)
        self.kb_dict = {_['url']: _ for _ in kb}

        # # deal with duplicate candidate
        # for data_name, curr_cand in self.candidate_results.items():
        #     in_set = []
        #     update_cand = []
        #     for a_cand, _ in curr_cand:
        #         if a_cand in in_set:
        #             continue
        #         else:
        #             in_set.append(a_cand)
        #             update_cand.append([a_cand, _])
        #     self.candidate_results[data_name] = update_cand
        #
        # # deal with missing kb
        # for data_name, curr_cand in self.candidate_results.items():
        #     update_cand = []
        #     for a_cand, _ in curr_cand:
        #         if a_cand in self.kb_dict.keys():
        #             update_cand.append([a_cand, _])
        #     self.candidate_results[data_name] = update_cand

        print(f'initialize dataset, use short_answer_prompt: {self.short_answer_prompt}')

        annotation = []
        for dummy_count, item in enumerate(self.dataframe):
            flag = True

            if 'dataset_image_path' in item.keys():
                img_path = item['dataset_image_path']
            else:
                img_path = oven_id2path[item['dataset_image_ids']]
                img_path = os.path.join('data/source', img_path)

            if not os.path.exists(img_path):
                flag = False

            # # for testing, repeat image 5 times
            item['image_path'] = img_path
            item['question_id'] = item['data_id']

            curr_id = str(item['data_id'])
            if 'infoseek' in curr_id and self.short_answer_prompt:
                item['question'] = item['question'] + '\nAnswer the question in a short phrase or single world.'
            # # for debug
            # # candidates = self.candidate_results['infoseek_val_00000000'][:self.candidate_topk]
            # candidates = self.candidate_results[curr_id][:self.candidate_topk]

            curr_out = item.copy()
            # curr_out['candidate'] = candidates
            curr_out['tuple_data_id'] = curr_id

            if flag:
                annotation.append(curr_out)
            else:
                continue

        print('dataset initialized')

        # sample training data
        self.data_ratio = config.run_config.data_ratio
        num_data_used = int(len(annotation) * self.data_ratio)
        random.shuffle(annotation)
        annotation = annotation[:num_data_used]

        self.use_kb_image = config.run_config.use_kb_image
        self.additional_cand_text = config.run_config.additional_cand_text
        self.prompt_type = config.run_config.prompt_type

        # annotation = self.filter_out_too_long_prompts(annotation)
        self.dataid2anno = {}
        for i in annotation:
            self.dataid2anno[str(i['data_id'])] = copy.deepcopy(i)
        self.annotation = []

        print(f'Total Training obtain {len(self.dataid2anno)} samples')

        return

    def _download(self, use_origin_parquet=False):
        from verl.utils.fs import copy_to_local

        data_files = self.data_files if not use_origin_parquet else self.original_data_files
        for i, parquet_file in enumerate(data_files):
            self.data_files[i] = copy_to_local(src=parquet_file, cache_dir=self.cache_dir)

    def _read_files_and_tokenize(self):
        dataframes = []
        # debug_point()
        for parquet_file in self.data_files:
            # read parquet files and cache
            file_extension = os.path.splitext(parquet_file)[1]
            if file_extension == '.parquet':
                dataframe = datasets.load_dataset("parquet", data_files=parquet_file)["train"]
            elif file_extension == '.json':
                dataframe = datasets.load_dataset("json", data_files=parquet_file)["train"]
            else:
                raise NotImplementedError
            dataframes.append(dataframe)
        self.dataframe: datasets.Dataset = datasets.concatenate_datasets(dataframes)

        print(f"dataset len: {len(self.dataframe)}")

    def filter_out_too_long_prompts(self, annotation):
        filtered_annotation = []
        for example in tqdm(annotation):
            _, row_prompt, _ = self.make_message(example)
            if len(row_prompt) <= self.max_prompt_length:
                filtered_annotation.append(example)

        print(f"filter dataset len: {len(filtered_annotation)}")
        return filtered_annotation

    def resume_dataset_state(self):
        self.serialize_dataset = not hasattr(self, "original_data_files")
        # resume dataframe if not it's serialized in data.pt
        if not self.serialize_dataset:
            self._download(use_origin_parquet=True)  # download and resume from original parquet files
            self._read_files_and_tokenize()
        else:
            print(r"old dataloader ckpt file is used, please train from scratch for better ckpt performance")

    def __len__(self):
        # if len(self.annotation) > 3200:
        #     return len(self.annotation) - 3200
        return len(self.annotation)

    def make_message(self, example):
        image_path = []
        # debug_point()

        # format conversation
        gt_url = example['wikipedia_url']

        # candidate part
        # cand_url, cand_score = zip(*example['candidate'])

        # cand_kb = [self.kb_dict[_] for _ in cand_url]
        candidate_content_message = [{
            "type": "text",
            "text": 'Here are some articles:\n'
        }]

        if self.additional_cand_text:
            one_cand_format = '[ARTICLE{count}]: {title}.\n{intro}{cand_text}\n'
        else:
            one_cand_format = '[ARTICLE{count}]: {cand_text}\n'

        for count, ret_idx in enumerate(example['candidate']):
            if ret_idx not in example['ret'].keys():
                continue

            if example['ret'][ret_idx]['url'] not in self.kb_dict.keys():
                continue

            cand_text = example['ret'][ret_idx]['text']
            curr_cand = self.kb_dict[example['ret'][ret_idx]['url']]

            if self.additional_cand_text:
                if 'KB_text' in curr_cand.keys():
                    intro_part = truncate_words(curr_cand['KB_text'], 80)
                else:
                    intro_part = truncate_words(curr_cand['section_texts'][0], 80)

                if f"{curr_cand['title']} " == intro_part[:len(f"{curr_cand['title']} ")]:
                    intro_part = intro_part[len(f"{curr_cand['title']} "):]
                if intro_part[:-len(' ...')] in cand_text:
                    curr_text = one_cand_format.format(count=count, title=curr_cand['title'], intro='',
                                                       cand_text=cand_text)
                else:
                    curr_text = one_cand_format.format(count=count, title=curr_cand['title'],
                                                       intro=f'{intro_part}\n',
                                                       cand_text=cand_text)
            else:
                curr_text = one_cand_format.format(count=count, cand_text=cand_text)

            curr_img = None
            for curr_i in curr_cand['image_urls']:
                if curr_i is None or 'http' in curr_i:
                    continue
                else:
                    curr_img = curr_i
                    break

            candidate_content_message.append({
                "type": "text",
                "text": curr_text
            })

            if (curr_img is not None) and self.use_kb_image:
                candidate_content_message.append({
                    "type": "image",
                })
                image_path.append(curr_img)

        # query part
        query_text = f"Here is a question:\n{example['question']}\n"

        query_content_message = [
            {"type": "text",
             "text": query_text},
            {"type": "image"},
        ]
        image_path.append(example['image_path'])

        if self.prompt_type == 'normal':
            instruction_text = "Given the articles, the question, and the image, first analyze the details in the image and " \
                               "compare them with the descriptions in each article. Describe the reasoning process in the <think> " \
                               "</think> tags, explicitly verifying how well each article's content aligns with the visual details " \
                               "in the image. Then, analyse the information provided in articles carefully and answer " \
                               "the question in <answer> </answer> tags."
        elif self.prompt_type == 'evidence':
            instruction_text = "Given the articles, the question, and the image, first analyze the details in the image and " \
                               "compare them with the descriptions in each article. Describe the reasoning process in the <think> " \
                               "</think> tags, explicitly verifying how well each article's content aligns with the visual details " \
                               "in the image. Then, carefully analyze the material to answer the question. " \
                               "Provide the supporting information from the material within the <evidence> </evidence> tags, " \
                               "and output the answer within the <answer> </answer> tags. (e.g. <think> your thinking </think> <evidence> your evidence </evidence> <answer> your answer </answer>)"

        else:
            raise NotImplementedError


        instruction_context_message = [
            {"type": "text",
             "text": instruction_text},
        ]

        final_content_message = [
            {"role": "user",
             "content": candidate_content_message + query_content_message + instruction_context_message
             },
        ]

        # debug_point()
        gt_ans = example['answer'].split('|')[0].split('&&')[0]

        ################################

        ## just for notification
        messages = final_content_message
        row_dict = {
            'data_source': 'infoseek',
            'ability': 'KIVQA',
            'reward_model': {
                "ground_truth": gt_ans,
            },
            'extra_info': {
                'index': example['tuple_data_id'],
                'raw_problem': example['question'],
                'gt_url': gt_url,
                'split': None
            },
            '__index_level_0__': example['tuple_data_id']
        }

        if self.return_raw_chat:
            row_dict["raw_prompt"] = messages

        if self.prompt_type == 'evidence':
            row_dict['extra_info']['all_material'] = '\n'.join(
                [_["text"] for _ in candidate_content_message if _['type'] == 'text'])

        raw_prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

        return image_path, raw_prompt, row_dict


    def select_by_acc(self, data_id2acc, acc_mean, epoch_data, sample_variance):
        dataid2idx = {}

        acc_list = []
        for k, a in data_id2acc.items():
            dataid2idx[k] = len(dataid2idx)
            acc_list.append(a)

        idx2dataid = {v: k for k, v in dataid2idx.items()}

        def gaussian_sampling(scores, v, mu, num_samples):
            """
            Curriculum-based Gaussian sampling.

            Args:
                scores (list or np.ndarray): all sample expected accuracies (values between 0 and 1).
                v (float): variance of Gaussian distribution in normalized rank/value space.
                n (int): number of curriculum chunks (difficulty levels).
                k (int): current difficulty level (0 <= k < n).
                num_samples (int): number of samples to return.
                use_rank (bool): whether to use rank-based normalization (default: True).
                mu_start (float): curriculum mean at start (default 0.75).
                mu_end (float): curriculum mean at end (default 0.25).

            Returns:
                np.ndarray: sampled indices
            """
            scores = np.array(scores)
            indices = np.arange(len(scores))

            values = scores
            # curriculum mean: interpolate between mu_start -> mu_end
            print(f'mu: {mu:.4f}')

            # Gaussian probs
            probs = np.exp(-(values - mu) ** 2 / (2 * v))
            probs = probs / probs.sum()

            # sample indices
            sampled_idx = np.random.choice(indices, size=num_samples, replace=False, p=probs)

            return sampled_idx

        sampled_idx = gaussian_sampling(acc_list, sample_variance, acc_mean, epoch_data)

        sampled_dataid = [idx2dataid[_] for _ in sampled_idx]

        mean_acc = sum(acc_list) / len(acc_list)
        all_0 = 0
        all_1 = 0
        for i in acc_list:
            if i == 0:
                all_0 += 1
            if i == 1:
                all_1 += 1

        print(f'{"=" * 20}\nCurrent model average acc: {mean_acc} all_0: {all_0} all_1: {all_1}')
        print(f'========Sample of Selected Idx=========')
        for i in np.random.choice(sampled_idx, size=min(10, len(sampled_idx)), replace=False):
            print(f'IDX: {i} ACC: {acc_list[i]}')

        from collections import Counter
        import math

        sampled_acc = []
        for i in sampled_idx:
            sampled_acc.append(acc_list[i])

        binned_acc = []
        for acc in sampled_acc:
            # 限制在 [0, 1] 区间
            acc = min(max(acc, 0.0), 1.0)
            # 找 bin 起始位置
            bin_start = math.floor(acc * 10) / 10
            bin_end = bin_start + 0.1
            if acc == 1.0:  # 特殊情况：1.0 应该归到 0.9-1.0
                bin_start = 0.9
                bin_end = 1.0
            binned_acc.append(f"{bin_start:.1f}-{bin_end:.1f}")

        counter = Counter(binned_acc)

        print(f'========Sampled Acc of Distribution=========')
        for value, count in counter.items():
            print(f"{value}: {count}")

        return sampled_dataid


    def select_data(self, sample_state):
        # sampled_dataid = self.select_index(difficulty_estimation_state)
        data_id2acc = ray.get(sample_state.get.remote('A'))
        selected_idx = self.select_by_acc(data_id2acc, self.acc_mean, int(self.epoch_data * 1.2), self.sample_variance)

        self.annotation = []
        for k in selected_idx:
            if len(self.annotation) == self.epoch_data:
                break

            if k in self.dataid2anno:
                self.annotation.append(self.dataid2anno[k])

        # self.annotation = list(self.dataid2anno.values())
        print(f'total selected samples: {len(self.annotation)}')

        # empty cache


    def __getitem__(self, item):
        """
        Note that we also return the raw_input_ids so that it can be combined with other chat template
        """
        # debug_point()
        # example: dict = self.annotation[item]

        example: dict = self.annotation[item]
        new_example = example.copy()

        # 确保有gt的情况
        if not self.include_none_above:
            new_example['candidate'] = [str(_) for _ in range(self.curr_num_candidate)]
            # 考虑在没有gt的情况置入gt
            candidates_idx = [str(_) for _ in range(self.curr_num_candidate)]
            ret_text = [example['ret'][_]['text'] for _ in candidates_idx]
            if example['ret']['gt_url']['text'] not in ret_text:
                dummy_idx = item % self.curr_num_candidate
                new_example['candidate'][dummy_idx] = 'gt_url'
        else:
            new_example['candidate'] = [str(_) for _ in range(self.curr_num_candidate)]

        # # todo build up message
        image_path, raw_prompt, row_dict = self.make_message(new_example)

        assert self.processor is not None
        multi_modal_data = {}

        images = None
        if len(image_path) > 0:
            images = [process_image_kivqa(image) for image in image_path]
            # if self.image_key in row_dict:
            #     images = [process_image(image) for image in row_dict.pop(self.image_key)]
            multi_modal_data["image"] = images

        model_inputs = self.processor(text=[raw_prompt], images=images, return_tensors="pt")

        input_ids = model_inputs.pop("input_ids")
        attention_mask = model_inputs.pop("attention_mask")

        if "second_per_grid_ts" in model_inputs:
            model_inputs.pop("second_per_grid_ts")

        # There's a trap here, multi_modal_inputs has to be a dict, not BatchFeature
        row_dict["multi_modal_data"] = multi_modal_data
        row_dict["multi_modal_inputs"] = dict(model_inputs)

        # second_per_grid_ts isn't used for training, just for mrope
        row_dict["multi_modal_inputs"].pop("second_per_grid_ts", None)

        input_ids, attention_mask = verl_F.postprocess_data(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=self.max_prompt_length,
            pad_token_id=self.tokenizer.pad_token_id,
            left_pad=True,
            truncation=self.truncation,
        )

        if self.processor is not None and self.processor.image_processor.__class__.__name__ == "Qwen2VLImageProcessor":
            from verl.models.transformers.qwen2_vl import get_rope_index

            position_ids = [
                get_rope_index(
                    self.processor,
                    input_ids=input_ids[0],
                    image_grid_thw=model_inputs.get("image_grid_thw"),
                    video_grid_thw=model_inputs.get("video_grid_thw"),
                    second_per_grid_ts=model_inputs.get("second_per_grid_ts"),
                    attention_mask=attention_mask[0],
                )
            ]  # (1, 3, seq_len)

        else:
            position_ids = compute_position_id_with_mask(attention_mask)

        row_dict["input_ids"] = input_ids[0]
        row_dict["attention_mask"] = attention_mask[0]
        row_dict["position_ids"] = position_ids[0]

        raw_prompt_ids = self.tokenizer.encode(raw_prompt, add_special_tokens=False)
        if len(raw_prompt_ids) > self.max_prompt_length:
            if self.truncation == "left":
                raw_prompt_ids = raw_prompt_ids[-self.max_prompt_length:]
            elif self.truncation == "right":
                raw_prompt_ids = raw_prompt_ids[: self.max_prompt_length]
            elif self.truncation == "error":
                raise RuntimeError(f"Prompt length {len(raw_prompt_ids)} is longer than {self.max_prompt_length}.")

        row_dict["raw_prompt_ids"] = raw_prompt_ids
        # encode prompts without chat template

        # add index for each prompt
        index = row_dict.get("extra_info", {}).get("index", 0)
        row_dict["index"] = index

        return row_dict

    def __getstate__(self):
        if not self.serialize_dataset:
            state = self.__dict__.copy()

            if "dataframe" in state:
                del state["dataframe"]
            return state

        return self.__dict__.copy()


class KIVQACurriculumNoGtDataset(Dataset):
    """
    We assume the dataset contains a column that contains prompts and other information
    """

    def __init__(
            self,
            data_files: Union[str, List[str]],
            candidate_path: str,
            tokenizer: PreTrainedTokenizer,
            config: DictConfig,
            processor: Optional[ProcessorMixin] = None,
            include_none_above=False,
            init_difficulty_level=1
    ):
        if not isinstance(data_files, (List, ListConfig)):
            data_files = [data_files]

        # debug_point()

        self.include_none_above = include_none_above
        self.shuffle_candidate = config.run_config.get("shuffle_candidate", False)

        self.data_files = copy.deepcopy(data_files)
        self.original_data_files = copy.deepcopy(data_files)  # use for resume
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config

        self.cache_dir = os.path.expanduser(config.get("cache_dir", "~/.cache/verl/rlhf"))
        self.prompt_key = config.get("prompt_key", "prompt")
        self.image_key = config.get("image_key", "images")
        self.video_key = config.get("video_key", "videos")
        self.max_prompt_length = config.get("max_prompt_length", 1024)

        self.return_raw_chat = config.get("return_raw_chat", False)
        self.truncation = config.get("truncation", "error")
        self.filter_overlong_prompts = config.get("filter_overlong_prompts", True)

        self.num_workers = config.get("filter_overlong_prompts_workers", max(1, os.cpu_count() // 4))
        self.num_workers = min(self.num_workers, os.cpu_count())

        # whether to store the dataset in state_dict()
        # default not store
        self.serialize_dataset = False
        # self._download()
        self._read_files_and_tokenize()

        # load related data
        with open(config.oven_id2path_path, 'r') as f:
            oven_id2path = json.load(f)

        with open(candidate_path, 'r') as f:
            self.candidate_results = json.load(f)

        with open(config.kb_file, 'r') as f:
            kb = json.load(f)
        self.kb_dict = {_['url']: _ for _ in kb}

        # deal with duplicate candidate
        for data_name, curr_cand in self.candidate_results.items():
            in_set = []
            update_cand = []
            for a_cand, _ in curr_cand:
                if a_cand in in_set:
                    continue
                else:
                    in_set.append(a_cand)
                    update_cand.append([a_cand, _])
            self.candidate_results[data_name] = update_cand

        # deal with missing kb
        for data_name, curr_cand in self.candidate_results.items():
            update_cand = []
            for a_cand, _ in curr_cand:
                if a_cand in self.kb_dict.keys():
                    update_cand.append([a_cand, _])
            self.candidate_results[data_name] = update_cand

        self.candidate_topk = config.run_config.candidate_topk

        annotation = []
        for item in tqdm(self.dataframe, desc='initialize dataset'):
            flag = True
            img_path = oven_id2path[item['dataset_image_ids']]
            img_path = os.path.join('data/source', img_path)

            if not os.path.exists(img_path):
                flag = False

            # # for testing, repeat image 5 times
            item['image_path'] = img_path
            item['question_id'] = item['data_id']

            curr_id = item['data_id']
            # for debug
            # candidates = self.candidate_results['infoseek_val_00000000'][:self.candidate_topk]
            candidates = self.candidate_results[curr_id][:self.candidate_topk]
            candidates_url = [_[0] for _ in candidates]

            # if self.shuffle_candidate:
            #     random.shuffle(candidates_url)

            if item['wikipedia_url'] not in candidates_url and (not self.include_none_above):
                # mimic random
                candidates[-1] = [item['wikipedia_url'], 1.0]

            curr_out = item.copy()
            curr_out['candidate'] = candidates
            curr_out['candidate_all'] = self.candidate_results[curr_id][:50]
            curr_out['tuple_data_id'] = curr_id

            if flag:
                annotation.append(curr_out)
            else:
                continue

        # sample training data
        self.data_ratio = config.run_config.data_ratio
        num_data_used = int(len(annotation) * self.data_ratio)
        random.shuffle(annotation)
        annotation = annotation[:num_data_used]

        self.use_kb_image = config.run_config.use_kb_image
        self.additional_cand_text = config.run_config.additional_cand_text
        self.prompt_type = config.run_config.prompt_type

        annotation = self.filter_out_too_long_prompts(annotation)
        self.annotation = annotation

        self.curr_num_candidate = init_difficulty_level
        self.max_num_cand = self.candidate_topk

        print(f'Finally obtain {len(self.annotation)} samples')
        # debug_point()
        return

    def _download(self, use_origin_parquet=False):
        from verl.utils.fs import copy_to_local

        data_files = self.data_files if not use_origin_parquet else self.original_data_files
        for i, parquet_file in enumerate(data_files):
            self.data_files[i] = copy_to_local(src=parquet_file, cache_dir=self.cache_dir)

    def _read_files_and_tokenize(self):
        dataframes = []
        for parquet_file in self.data_files:
            # read parquet files and cache
            file_extension = os.path.splitext(parquet_file)[1]
            if file_extension == '.parquet':
                dataframe = datasets.load_dataset("parquet", data_files=parquet_file)["train"]
            elif file_extension == '.json':
                dataframe = datasets.load_dataset("json", data_files=parquet_file)["train"]
            else:
                raise NotImplementedError
            dataframes.append(dataframe)
        self.dataframe: datasets.Dataset = datasets.concatenate_datasets(dataframes)

        print(f"dataset len: {len(self.dataframe)}")

    def filter_out_too_long_prompts(self, annotation):
        filtered_annotation = []
        for example in tqdm(annotation):
            _, row_prompt, _ = self.make_message(example)
            if len(row_prompt) <= self.max_prompt_length:
                filtered_annotation.append(example)

        print(f"filter dataset len: {len(filtered_annotation)}")
        return filtered_annotation

    def resume_dataset_state(self):
        self.serialize_dataset = not hasattr(self, "original_data_files")
        # resume dataframe if not it's serialized in data.pt
        if not self.serialize_dataset:
            self._download(use_origin_parquet=True)  # download and resume from original parquet files
            self._read_files_and_tokenize()
        else:
            print(r"old dataloader ckpt file is used, please train from scratch for better ckpt performance")

    def __len__(self):
        # if len(self.annotation) > 3200:
        #     return len(self.annotation) - 3200
        return len(self.annotation)

    def make_message(self, example):
        image_path = []

        # format conversation
        gt_url = example['wikipedia_url']

        # candidate part
        cand_url, cand_score = zip(*example['candidate'])
        cand_url_all, _ = zip(*example['candidate_all'])

        cand_kb = [self.kb_dict[_] for _ in cand_url]
        candidate_content_message = [{
            "type": "text",
            "text": 'Here are some articles:\n'
        }]

        if self.additional_cand_text:
            one_cand_format = '[ARTICLE{count}]: {title}.\n{intro}{cand_text}\n'
        else:
            one_cand_format = '[ARTICLE{count}]: {cand_text}\n'

        gt_in_cand = False
        for count, curr_cand in enumerate(cand_kb):
            if str(count) not in example['ret'].keys():
                continue

            if curr_cand['url'] == gt_url:
                gt_in_cand = True

            cand_text = example['ret'][str(count)]

            if self.additional_cand_text:
                if 'KB_text' in curr_cand.keys():
                    intro_part = truncate_words(curr_cand['KB_text'], 80)
                else:
                    intro_part = truncate_words(curr_cand['section_texts'][0], 80)

                if f"{curr_cand['title']} " == intro_part[:len(f"{curr_cand['title']} ")]:
                    intro_part = intro_part[len(f"{curr_cand['title']} "):]
                if intro_part[:-len(' ...')] in cand_text:
                    curr_text = one_cand_format.format(count=count, title=curr_cand['title'], intro='',
                                                       cand_text=cand_text)
                else:
                    curr_text = one_cand_format.format(count=count, title=curr_cand['title'],
                                                       intro=f'{intro_part}\n',
                                                       cand_text=cand_text)
            else:
                curr_text = one_cand_format.format(count=count, cand_text=cand_text)

            curr_img = None
            for curr_i in curr_cand['image_urls']:
                if curr_i is None or 'http' in curr_i:
                    continue
                else:
                    curr_img = curr_i
                    break

            candidate_content_message.append({
                "type": "text",
                "text": curr_text
            })

            if (curr_img is not None) and self.use_kb_image:
                candidate_content_message.append({
                    "type": "image",
                })
                image_path.append(curr_img)

        # query part
        query_text = f"Here is a question:\n{example['question']}\n"

        query_content_message = [
            {"type": "text",
             "text": query_text},
            {"type": "image"},
        ]
        image_path.append(example['image_path'])

        if self.prompt_type == 'normal':
            instruction_text = "Given the articles, the question, and the image, first analyze the details in the image and " \
                               "compare them with the descriptions in each article. Describe the reasoning process in the <think> " \
                               "</think> tags, explicitly verifying how well each article's content aligns with the visual details " \
                               "in the image. Then, analyse the information provided in articles carefully and answer " \
                               "the question in <answer> </answer> tags."
        elif self.prompt_type == 'evidence':
            instruction_text = "Given the articles, the question, and the image, first analyze the details in the image and " \
                               "compare them with the descriptions in each article. Describe the reasoning process in the <think> " \
                               "</think> tags, explicitly verifying how well each article's content aligns with the visual details " \
                               "in the image. Then, carefully analyze the material to answer the question. " \
                               "Provide the supporting information from the material within the <evidence> </evidence> tags, " \
                               "and output the answer within the <answer> </answer> tags. (e.g. <think> your thinking </think> <evidence> your evidence </evidence> <answer> your answer </answer>)"

        else:
            raise NotImplementedError


        instruction_context_message = [
            {"type": "text",
             "text": instruction_text},
        ]

        final_content_message = [
            {"role": "user",
             "content": candidate_content_message + query_content_message + instruction_context_message
             },
        ]

        gt_ans = example['answer']

        ################################

        ## just for notification
        messages = final_content_message
        row_dict = {
            'data_source': 'infoseek',
            'ability': 'KIVQA',
            'reward_model': {
                "ground_truth": gt_ans,
            },
            'extra_info': {
                'index': example['tuple_data_id'],
                'raw_problem': example['question'],
                'gt_url': gt_url,
                'split': None
            },
            '__index_level_0__': example['tuple_data_id']
        }

        if self.return_raw_chat:
            row_dict["raw_prompt"] = messages

        if self.prompt_type == 'evidence':
            row_dict['extra_info']['all_material'] = '\n'.join(
                [_["text"] for _ in candidate_content_message if _['type'] == 'text'])

        raw_prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

        return image_path, raw_prompt, row_dict

    def __getitem__(self, item):
        """
        Note that we also return the raw_input_ids so that it can be combined with other chat template
        """
        # debug_point()
        # example: dict = self.annotation[item]

        # debug_point()
        example: dict = self.annotation[item]
        new_example = example.copy()
        new_example['candidate'] = new_example['candidate'][:self.curr_num_candidate]

        # # todo build up message
        image_path, raw_prompt, row_dict = self.make_message(new_example)

        assert self.processor is not None
        multi_modal_data = {}

        images = None
        if len(image_path) > 0:
            images = [process_image_kivqa(image) for image in image_path]
            # if self.image_key in row_dict:
            #     images = [process_image(image) for image in row_dict.pop(self.image_key)]
            multi_modal_data["image"] = images

        model_inputs = self.processor(text=[raw_prompt], images=images, return_tensors="pt")

        input_ids = model_inputs.pop("input_ids")
        attention_mask = model_inputs.pop("attention_mask")

        if "second_per_grid_ts" in model_inputs:
            model_inputs.pop("second_per_grid_ts")

        # There's a trap here, multi_modal_inputs has to be a dict, not BatchFeature
        row_dict["multi_modal_data"] = multi_modal_data
        row_dict["multi_modal_inputs"] = dict(model_inputs)

        # second_per_grid_ts isn't used for training, just for mrope
        row_dict["multi_modal_inputs"].pop("second_per_grid_ts", None)

        input_ids, attention_mask = verl_F.postprocess_data(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=self.max_prompt_length,
            pad_token_id=self.tokenizer.pad_token_id,
            left_pad=True,
            truncation=self.truncation,
        )

        if self.processor is not None and self.processor.image_processor.__class__.__name__ == "Qwen2VLImageProcessor":
            from verl.models.transformers.qwen2_vl import get_rope_index

            position_ids = [
                get_rope_index(
                    self.processor,
                    input_ids=input_ids[0],
                    image_grid_thw=model_inputs.get("image_grid_thw"),
                    video_grid_thw=model_inputs.get("video_grid_thw"),
                    second_per_grid_ts=model_inputs.get("second_per_grid_ts"),
                    attention_mask=attention_mask[0],
                )
            ]  # (1, 3, seq_len)

        else:
            position_ids = compute_position_id_with_mask(attention_mask)

        row_dict["input_ids"] = input_ids[0]
        row_dict["attention_mask"] = attention_mask[0]
        row_dict["position_ids"] = position_ids[0]

        raw_prompt_ids = self.tokenizer.encode(raw_prompt, add_special_tokens=False)
        if len(raw_prompt_ids) > self.max_prompt_length:
            if self.truncation == "left":
                raw_prompt_ids = raw_prompt_ids[-self.max_prompt_length:]
            elif self.truncation == "right":
                raw_prompt_ids = raw_prompt_ids[: self.max_prompt_length]
            elif self.truncation == "error":
                raise RuntimeError(f"Prompt length {len(raw_prompt_ids)} is longer than {self.max_prompt_length}.")

        row_dict["raw_prompt_ids"] = raw_prompt_ids
        # encode prompts without chat template

        # add index for each prompt
        index = row_dict.get("extra_info", {}).get("index", 0)
        row_dict["index"] = index

        return row_dict

    def __getstate__(self):
        if not self.serialize_dataset:
            state = self.__dict__.copy()

            if "dataframe" in state:
                del state["dataframe"]
            return state

        return self.__dict__.copy()


class KIVQAGtCurriculumDataset(KIVQADataset):
    def __init__(self, data_files: Union[str, List[str]], candidate_path: str, tokenizer: PreTrainedTokenizer,
                 config: DictConfig, processor: Optional[ProcessorMixin] = None):
        super().__init__(data_files, candidate_path, tokenizer, config, processor)

        self.curr_num_candidate = 1
        self.max_num_cand = self.candidate_topk

        return

    def __getitem__(self, item):
        """
        Note that we also return the raw_input_ids so that it can be combined with other chat template
        """
        # debug_point()
        example: dict = self.annotation[item]
        new_example = example.copy()
        gt_url = example['wikipedia_url']
        new_example['candidate'] = new_example['candidate'][:self.curr_num_candidate]
        candidates_url = [_[0] for _ in new_example['candidate']]
        if gt_url not in candidates_url:
            new_example['candidate'][-1] = [example['wikipedia_url'], 1.0]

        # # todo build up message
        image_path, raw_prompt, row_dict = self.make_message(new_example)

        assert self.processor is not None
        multi_modal_data = {}

        images = None
        if len(image_path) > 0:
            images = [process_image_kivqa(image) for image in image_path]
            # if self.image_key in row_dict:
            #     images = [process_image(image) for image in row_dict.pop(self.image_key)]
            multi_modal_data["image"] = images

        model_inputs = self.processor(text=[raw_prompt], images=images, return_tensors="pt")

        input_ids = model_inputs.pop("input_ids")
        attention_mask = model_inputs.pop("attention_mask")

        if "second_per_grid_ts" in model_inputs:
            model_inputs.pop("second_per_grid_ts")

        # There's a trap here, multi_modal_inputs has to be a dict, not BatchFeature
        row_dict["multi_modal_data"] = multi_modal_data
        row_dict["multi_modal_inputs"] = dict(model_inputs)

        # second_per_grid_ts isn't used for training, just for mrope
        row_dict["multi_modal_inputs"].pop("second_per_grid_ts", None)

        input_ids, attention_mask = verl_F.postprocess_data(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=self.max_prompt_length,
            pad_token_id=self.tokenizer.pad_token_id,
            left_pad=True,
            truncation=self.truncation,
        )

        if self.processor is not None and self.processor.image_processor.__class__.__name__ == "Qwen2VLImageProcessor":
            from verl.models.transformers.qwen2_vl import get_rope_index

            position_ids = [
                get_rope_index(
                    self.processor,
                    input_ids=input_ids[0],
                    image_grid_thw=model_inputs.get("image_grid_thw"),
                    video_grid_thw=model_inputs.get("video_grid_thw"),
                    second_per_grid_ts=model_inputs.get("second_per_grid_ts"),
                    attention_mask=attention_mask[0],
                )
            ]  # (1, 3, seq_len)

        else:
            position_ids = compute_position_id_with_mask(attention_mask)

        row_dict["input_ids"] = input_ids[0]
        row_dict["attention_mask"] = attention_mask[0]
        row_dict["position_ids"] = position_ids[0]

        raw_prompt_ids = self.tokenizer.encode(raw_prompt, add_special_tokens=False)
        if len(raw_prompt_ids) > self.max_prompt_length:
            if self.truncation == "left":
                raw_prompt_ids = raw_prompt_ids[-self.max_prompt_length:]
            elif self.truncation == "right":
                raw_prompt_ids = raw_prompt_ids[: self.max_prompt_length]
            elif self.truncation == "error":
                raise RuntimeError(f"Prompt length {len(raw_prompt_ids)} is longer than {self.max_prompt_length}.")

        row_dict["raw_prompt_ids"] = raw_prompt_ids
        # encode prompts without chat template

        # add index for each prompt
        index = row_dict.get("extra_info", {}).get("index", 0)
        row_dict["index"] = index

        return row_dict


class KIVQAGtSampleCurriculumDataset(KIVQADataset):
    def __init__(self, data_files: Union[str, List[str]], candidate_path: str, tokenizer: PreTrainedTokenizer,
                 config: DictConfig, processor: Optional[ProcessorMixin] = None):
        super().__init__(data_files, candidate_path, tokenizer, config, processor)

        self.max_num_cand = self.candidate_topk
        self.name2idx = {}
        for count, curr_cand in enumerate(self.annotation):
            curr_cand['curr_num_sample'] = self.candidate_topk
            self.name2idx[curr_cand['data_id']] = count

        return

    def update_difficulty(self, index_name, delta):
        curr_count = self.name2idx[index_name]
        self.annotation[curr_count]['curr_num_sample'] += delta
        self.annotation[curr_count]['curr_num_sample'] = min(self.annotation[curr_count]['curr_num_sample'],
                                                             self.max_num_cand)
        self.annotation[curr_count]['curr_num_sample'] = max(self.annotation[curr_count]['curr_num_sample'], 0)
        return

    def __getitem__(self, item):
        """
        Note that we also return the raw_input_ids so that it can be combined with other chat template
        """
        # debug_point()
        example: dict = self.annotation[item]
        new_example = example.copy()
        gt_url = example['wikipedia_url']
        new_example['candidate'] = new_example['candidate'][:new_example['curr_num_sample']]
        candidates_url = [_[0] for _ in new_example['candidate']]
        if gt_url not in candidates_url:
            new_example['candidate'][-1] = [example['wikipedia_url'], 1.0]

        # # todo build up message
        image_path, raw_prompt, row_dict = self.make_message(new_example)

        assert self.processor is not None
        multi_modal_data = {}

        images = None
        if len(image_path) > 0:
            images = [process_image_kivqa(image) for image in image_path]
            # if self.image_key in row_dict:
            #     images = [process_image(image) for image in row_dict.pop(self.image_key)]
            multi_modal_data["image"] = images

        model_inputs = self.processor(text=[raw_prompt], images=images, return_tensors="pt")

        input_ids = model_inputs.pop("input_ids")
        attention_mask = model_inputs.pop("attention_mask")

        if "second_per_grid_ts" in model_inputs:
            model_inputs.pop("second_per_grid_ts")

        # There's a trap here, multi_modal_inputs has to be a dict, not BatchFeature
        row_dict["multi_modal_data"] = multi_modal_data
        row_dict["multi_modal_inputs"] = dict(model_inputs)

        # second_per_grid_ts isn't used for training, just for mrope
        row_dict["multi_modal_inputs"].pop("second_per_grid_ts", None)

        input_ids, attention_mask = verl_F.postprocess_data(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=self.max_prompt_length,
            pad_token_id=self.tokenizer.pad_token_id,
            left_pad=True,
            truncation=self.truncation,
        )

        if self.processor is not None and self.processor.image_processor.__class__.__name__ == "Qwen2VLImageProcessor":
            from verl.models.transformers.qwen2_vl import get_rope_index

            position_ids = [
                get_rope_index(
                    self.processor,
                    input_ids=input_ids[0],
                    image_grid_thw=model_inputs.get("image_grid_thw"),
                    video_grid_thw=model_inputs.get("video_grid_thw"),
                    second_per_grid_ts=model_inputs.get("second_per_grid_ts"),
                    attention_mask=attention_mask[0],
                )
            ]  # (1, 3, seq_len)

        else:
            position_ids = compute_position_id_with_mask(attention_mask)

        row_dict["input_ids"] = input_ids[0]
        row_dict["attention_mask"] = attention_mask[0]
        row_dict["position_ids"] = position_ids[0]

        raw_prompt_ids = self.tokenizer.encode(raw_prompt, add_special_tokens=False)
        if len(raw_prompt_ids) > self.max_prompt_length:
            if self.truncation == "left":
                raw_prompt_ids = raw_prompt_ids[-self.max_prompt_length:]
            elif self.truncation == "right":
                raw_prompt_ids = raw_prompt_ids[: self.max_prompt_length]
            elif self.truncation == "error":
                raise RuntimeError(f"Prompt length {len(raw_prompt_ids)} is longer than {self.max_prompt_length}.")

        row_dict["raw_prompt_ids"] = raw_prompt_ids
        # encode prompts without chat template

        # add index for each prompt
        index = row_dict.get("extra_info", {}).get("index", 0)
        row_dict["index"] = index

        return row_dict
