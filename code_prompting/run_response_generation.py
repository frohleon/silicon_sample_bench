import pandas as pd
import numpy as np
import os, json
from collections import Counter

os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
os.environ["FLASHINFER_DISABLE_JIT"] = "1"

from vllm import LLM, SamplingParams

### set up gemma 3
llm = LLM(
    model="google/gemma-3-12b-it",
    gpu_memory_utilization=0.95,
    max_model_len=2500, # max prompt length is 2033,
    enable_prefix_caching = True,
)

### prepare prompts
with open('personas.json', 'r') as f:
    personas = json.load(f)

with open('personas_demographics.json', 'r') as f:
    personas_demo = json.load(f)

with open('outcomes.json', 'rb') as f:
    outcomes = json.load(f)

conditions = {}
for filename in os.listdir('conditions'):
    if not filename.startswith('.'):
        with open('conditions/'+filename, 'r') as f:
            txt = f.readlines()
        conditions[filename.split('.')[0]] = txt[0]

def create_prompt_control(condition_text, persona, outcome_text, outcome_responses):
    prompt_list = [
        "Your task is to predict the survey response of a given participant.",
        "This is the profile of the participant: " + str(persona),
        "This is the survey question for which you will predict the participant's response: " + outcome_text,
        "Choose one of the following responses: " + str(outcome_responses),
        "Your response may only contain the numeric response key, not the value or any additional text or formating.", 
        "Return just the plain integer response key." 
    ]
    return '\n'.join(prompt_list)

def create_prompt_age(condition_text, persona, outcome_text, outcome_responses):
    prompt_list = [
        "Your task is to predict the survey response of a given participant.",
        "This is the profile of the participant: " + str(persona),
        "This is the survey question for which you will predict the participant's response: " + outcome_text,
        "The response needs to be in the range from 1920 to 2008.",
        "Your response may only contain the integer year of birth, no additional text or formating.", 
        "Return just the plain integer year." 
    ]
    return '\n'.join(prompt_list)

# normal prompts
def create_prompt_outcome_run1(condition_text, persona, outcome_text, outcome_scale):
    prompt_list = [
        "Your task is to predict the survey response of a given participant.",
        "This is a brief description of the survey:",
        "A between-subjects field experiment testing 16 text-based interventions to increase trust in climate scientists against a control condition.", 
        "The sample is N=18,000 U.S. adults (1,000 per intervention plus 2,000 control), recruited from an opt-in panel under census-based cross quotas on gender x age and gender x race/ethnicity.", 
        "The primary outcome is a 12-item multidimensional trust composite; secondary and tertiary outcomes span funding perceptions, policy attitudes, institutional trust, climate beliefs and behaviors, and two behavioral measures:", 
        "a real-money donation decision and a newsletter sign-up.",
        "This is the condition that the participant is being exposed to: " + condition_text,
        "This is the profile of the participant: " + str(persona),
        "This is the survey question for which you will predict the participant's response: " + outcome_text,
        "The response is on a scale from 0 to 100, with " + outcome_scale,
        "Your response may only contain the integer response between 0 and 100, no additional text or formating.", 
        "Return just the plain integer response value." 
    ]
    return '\n'.join(prompt_list)

def create_prompt_outcome_category_run1(condition_text, persona, outcome_text, outcome_responses):
    prompt_list = [
        "Your task is to predict the survey response of a given participant.",
        "This is a brief description of the survey:",
        "A between-subjects field experiment testing 16 text-based interventions to increase trust in climate scientists against a control condition.", 
        "The sample is N=18,000 U.S. adults (1,000 per intervention plus 2,000 control), recruited from an opt-in panel under census-based cross quotas on gender x age and gender x race/ethnicity.", 
        "The primary outcome is a 12-item multidimensional trust composite; secondary and tertiary outcomes span funding perceptions, policy attitudes, institutional trust, climate beliefs and behaviors, and two behavioral measures:", 
        "a real-money donation decision and a newsletter sign-up.",
        "This is the condition that the participant is being exposed to: " + condition_text,
        "This is the profile of the participant: " + str(persona),
        "This is the survey question for which you will predict the participant's response: " + outcome_text,
        "Choose one of the following responses: " + str(outcome_responses),
        "Your response may only contain the numeric response key, not the value or any additional text or formating.", 
        "Return just the plain integer response key." 
    ]
    return '\n'.join(prompt_list)

# imperfect prompts 
def create_prompt_outcome(condition_text, persona, outcome_text, outcome_scale):
    prompt_list = [
        "Your task is to predict the survey response of a given participant.",
        "This is a brief description of the survey:",
        "A between-subjects field experiment testing 16 text-based interventions to increase trust in climate scientists against a control condition.", 
        "The sample is N=18,000 U.S. adults (1,000 per intervention plus 2,000 control), recruited from an opt-in panel under census-based cross quotas on gender x age and gender x race/ethnicity.", 
        "The primary outcome is a 12-item multidimensional trust composite; secondary and tertiary outcomes span funding perceptions, policy attitudes, institutional trust, climate beliefs and behaviors, and two behavioral measures:", 
        "a real-money donation decision and a newsletter sign-up.",
        "This is the condition that the participant is being exposed to: " + condition_text,
        "This is the profile of the participant: " + str(persona),
        "This is the survey question for which you will predict the participant's response: " + outcome_text,
        "The response is on a scale from 0 to 100, with " + outcome_scale,
        "Your response may only contain the integer response between 0 and 100, no additional text or formating.", 
        "Return just the plain integer response value.",
        "When choosing your response, consider that human survey participants - especially when recruited online - are oftentimes not paying full attention to the conditioning text and survey questions.",
        "They oftentimes only skim longer texts and fall into particular response patterns after some time.",
        "Sometimes they might not provide a response altogether. You could do the same by returning only a value of '-1'.",
        "Consider known survey biases and potentially missing values when generating the response."
    ]
    return '\n'.join(prompt_list)

def create_prompt_outcome_category(condition_text, persona, outcome_text, outcome_responses):
    prompt_list = [
        "Your task is to predict the survey response of a given participant.",
        "This is a brief description of the survey:",
        "A between-subjects field experiment testing 16 text-based interventions to increase trust in climate scientists against a control condition.", 
        "The sample is N=18,000 U.S. adults (1,000 per intervention plus 2,000 control), recruited from an opt-in panel under census-based cross quotas on gender x age and gender x race/ethnicity.", 
        "The primary outcome is a 12-item multidimensional trust composite; secondary and tertiary outcomes span funding perceptions, policy attitudes, institutional trust, climate beliefs and behaviors, and two behavioral measures:", 
        "a real-money donation decision and a newsletter sign-up.",
        "This is the condition that the participant is being exposed to: " + condition_text,
        "This is the profile of the participant: " + str(persona),
        "This is the survey question for which you will predict the participant's response: " + outcome_text,
        "Choose one of the following responses: " + str(outcome_responses),
        "Your response may only contain the numeric response key, not the value or any additional text or formating.", 
        "Return just the plain integer response key.",
        "When choosing your response, consider that human survey participants - especially when recruited online - are oftentimes not paying full attention to the conditioning text and survey questions.",
        "They oftentimes only skim longer texts and fall into particular response patterns after some time.",
        "Sometimes they might not provide a response altogether. You could do the same by returning only a value of '-1'.",
        "Consider known survey biases and potentially missing values when generating the response."
    ]
    return '\n'.join(prompt_list)

### subsample to 500 personas
personas_keys = [k for k in personas.keys()]
personas_keys_sampled = [str(e) for e in np.random.choice(personas_keys, 500, replace=False)]
personas_keys_sampled.sort()
personas_sampled = {k:personas[k] for k in personas_keys_sampled}

### augment personas with demographics
df_prompts = pd.read_csv('prompts_run1/apple aardvark/apple aardvark_prompts.csv',index_col=0)
personas_1 = list(set(df_prompts['persona']))
personas_1.sort()

personas_augmented = {k: personas_demo[k] | personas[k] for k in personas_1}

### create prompts for experiments
for condition_key, condition_text in conditions.items():
    if not os.path.exists('prompts/'+condition_key):
        os.mkdir('prompts/'+condition_key)
    prompts = []
    for outcome_key, outcome_dict in outcomes.items():
        # if outcome_dict['type'] in ['Outcome','Outcome_Category']: # only non-outcome variables
        #     continue
        for persona_key, persona in personas_augmented.items(): # subsampled personas
            outcome_text = outcome_dict['question']
            outcome_type = outcome_dict['type']
            if outcome_type == 'Control':
                outcome_responses = outcome_dict['choices']
                prompt = create_prompt_control(None, persona, outcome_text, outcome_responses)
            elif outcome_type == 'Age':
                prompt = create_prompt_age(None, persona, outcome_text, None)
            elif outcome_type == 'Outcome':
                outcome_scale_range = outcome_dict['range']
                outcome_scale = f"a value of 0 representing '{outcome_scale_range['0']}' and a value of 100 representing '{outcome_scale_range['100']}'."
                prompt = create_prompt_outcome(condition_text, persona, outcome_text, outcome_scale)
            elif outcome_type == 'Outcome_Category': 
                outcome_responses = outcome_dict['choices']
                prompt = create_prompt_outcome_category(condition_text, persona, outcome_text, outcome_responses)
            else:
                print('ERROR')
            info_prompt = [condition_key, outcome_key, persona_key, prompt]
            prompts.append(info_prompt)
    df_prompts = pd.DataFrame(prompts, columns=['condition','outcome','persona','prompt'])
    df_prompts.to_csv(f'prompts/{condition_key}/{condition_key}_prompts.csv')

### batch generate responses
### responses for outcome variables and demographic variables have been generated in two separate runs; therefore, prompts_demo and results_demo exist in addition to prompts and results, which contain the prompts and results for the outcome variables
params = SamplingParams(temperature=1.0, max_tokens=16, n=1, seed=42)

for condition in os.listdir('prompts'):
    print(condition)
    # load prompts; prepare results folder
    if not os.path.exists('results/'+condition):
        os.mkdir('results/'+condition)
    df_prompts = pd.read_csv(f'prompts/{condition}/{condition}_prompts.csv', index_col=0)
    # generate responses
    prompts_chat = [[{"role": "user", "content": p}] for p in df_prompts.loc[:,'prompt']]
    prediction_response = llm.chat(
        prompts_chat, 
        params,
        chat_template_kwargs={"enable_thinking": False})
    # process and store responses
    list_responses = [o.outputs[0].text for o in prediction_response]
    df_prompts = df_prompts.drop('prompt', axis=1)
    df_prompts.loc[:,'response'] = list_responses
    df_prompts.to_csv(f'results/{condition}/{condition}_results.csv')