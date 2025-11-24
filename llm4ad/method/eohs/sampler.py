from __future__ import annotations

import re
from typing import Tuple, List, Dict

from ...base import LLM, SampleTrimmer, Function, Program
import traceback


class EoHSSampler:
    def __init__(self, sampler: LLM, template_program: str | Program):
        self._sampler = sampler
        self._template_program = template_program

    def get_thought_and_function(self, prompt: str) -> Tuple[str, Function]:
        response = self._sampler.draw_sample(prompt)
        # print('---response', response)
        thought = self.__class__.trim_thought_from_response(response)
        code = SampleTrimmer.trim_preface_of_function(response)
        # print('---thought', thought)
        function = SampleTrimmer.sample_to_function(code, self._template_program)
        # print('====== function', function)
        return thought, function

    # @classmethod
    # def trim_thought_from_response(cls, response: str) -> str | None:
    #     try:
    #         pattern = r'\{.*?\}'  # Compared with r'\{(.*)\}'
    #         bracketed_texts = re.findall(pattern, response)
    #         return bracketed_texts[0]
    #     except:
    #         print(response)
    #         traceback.print_exc()
    #         return None

    @classmethod
    def trim_thought_from_response(cls, response: str) -> str | None:
        try:
            pattern = r'<<\s*(.*?)\s*>>'
            bracketed_texts = re.findall(pattern, response)
            return bracketed_texts[0]
        except Exception as e:
            print(response)
            traceback.print_exc()
            print(f"Error at trim_thought_from_response in sampler.py: {e}")
            return None

