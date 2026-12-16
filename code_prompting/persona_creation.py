import json, os, re
import pandas as pd

### import wvs_us materials
with open('wvs_us/wvs_us_id_response_mapping.json', 'rb') as f:
    survey_id_response = json.load(f)

with open('wvs_us/wvs_us_id_name_mapping.json', 'rb') as f:
    survey_id_name = json.load(f)

with open('wvs_us/wvs_us_id_type_mapping.json', 'rb') as f:
    survey_id_type = json.load(f)

survey_codebook = pd.read_excel('wvs_us/wvs_us_codebook.xlsx', index_col=0)
survey_data = pd.read_excel('wvs_us/wvs_us_data.xlsx', index_col=0) # wvs_us_data.xlsx not provided in public repository; WVS license does not allow redistribution of data files; visit https://www.worldvaluessurvey.org/WVSDocumentationWV7.jsp to download WVS Wave 7 data for the US

### subset to relevant persona variable candidates
survey_variables = survey_codebook[survey_codebook['var_type'].isin([1,2,3])]
variables_list = [f"({row['var_name']}, {row['var_paraphrase']})" for i, row in survey_variables.iterrows()]

### import outcome questions
with open('outcomes.json', 'rb') as f:
    outcomes = json.load(f)

outcomes_list = [q['question'] for q in outcomes.values()]

### create prompt for attribute selection
selection_prompt_list = [
        "Your task is to select the most relevant survey variables for predicting the responses of human survey participants for a number of outcomes related to trust in climate scientists.",
        "This is a brief description of the survey:", 
        "A between-subjects field experiment testing 16 text-based interventions to increase trust in climate scientists against a control condition.", 
        "The sample is N=18,000 U.S. adults (1,000 per intervention plus 2,000 control), recruited from an opt-in panel under census-based cross quotas on gender x age and gender x race/ethnicity.", 
        "The primary outcome is a 12-item multidimensional trust composite; secondary and tertiary outcomes span funding perceptions, policy attitudes, institutional trust, climate beliefs and behaviors, and two behavioral measures:", 
        "a real-money donation decision and a newsletter sign-up.",
        "Specifically, an LLM-based zero-shot persona prompting approach will be used to predict the responses of individual human survey participants to the following set of outcomes.",
        "Set of outcome survey questions:\n" + "\n".join(outcomes_list),
        "\nGiven this set of outcomes, your task is to select the most important survey variables that should be included in the persona descriptions, thus conditioning the LLM-based response prediction.",
        "This is the list of available survey variables - each entry consists of (var_name, var_description):\n" + "\n".join(variables_list),
        "\nSelect the 10 survey variables that you think are necessary to achieve the best performance in predicting individual human survey responses for the given set of outcomes, all related to trust in climate scientists.",
        "When selecting the 10 survey variables, consider which variables might determine how an individual living in the United States in the year 2026 thinks about climate scientists.",
        "Respond only with a list object featuring the var_name of the 10 selected survey variables.",
        "The var_name needs to be corresponding to a valid entry from the list of available survey variables.",
        "Do not add any additional text to your response, only the var_names separated by commas."
    ]

selection_prompt = " ".join(selection_prompt_list)
with open('selection_prompt.txt', 'w') as f:
    f.write(selection_prompt)

### prompt LLM for attribute selection
# see "run_attribute_selection.py"

### read in selected attributes
with open('selected_attributes.txt', 'r') as f:
    selected_attributes = [e.strip() for e in f.readlines()]

attributes_counts = []
for e in selected_attributes:
    ix = e[2:].find("'")
    ix2 = e[5+ix:].find(')')
    attributes_counts.append([e[2:ix+2],e[5+ix:5+ix2+ix]])

df_selected_attributes = pd.DataFrame(attributes_counts, columns=['var_name','count'])
selected_codebook = survey_codebook.merge(df_selected_attributes, on='var_name', how='left').astype({'count': float})
selected_codebook = selected_codebook.sort_values('count', ascending=False)[:11]
selected_codebook = selected_codebook.drop(297, axis=0)
selected_ids = list(selected_codebook.loc[:,'var_id'])
selected_ids.reverse()

### create personas (based on selected attributes)
survey_id_paraphrase = {row['var_id']: row['var_paraphrase'] for i, row in selected_codebook.iterrows()}
persona_data = survey_data.loc[:,selected_ids]
persona_data = persona_data.astype(str)
persona_data = persona_data.replace({'-1': 'Information not available'})
persona_data = persona_data.replace(survey_id_response)

wvs_us_336_mapping = {
    '840001': 'White, Non-Hispanic',
    '840002': 'Black, Non-Hispanic',
    '840003': 'Other, Non-Hispanic',
    '840004': 'Hispanic',
    '840005': 'Two plus, Non-Hispanic',
}

wvs_us_303_string = '''8 Albania 226 Equatorial Guinea 466 Mali 705 Slovenia 12 Algeria 231 Ethiopia 470 Malta 706 Somalia 16 American Samoa 232 Eritrea 474 Martinique 710 South Africa 20 Andorra 233 Estonia 478 Mauritania 724 Spain
 24 Angola 246 Finland 480 Mauritius 736 Sudan
 28 Antigua and Barbuda 250 France 484 Mexico 740 Suriname
 32 Argentina 268 Georgia 492 Monaco 752 Sweden
 51 Armenia 270 Gambia 496 Mongolia 756 Switzerland
 36 Australia 624 Guinea-Bissau 498 Moldova 760 Syria
 40 Austria 276 Germany 504 Morocco 410 South Korea
 31 Azerbaijan 288 Ghana 508 Mozambique 891 Serbia and Montenegro
 50 Bangladesh 292 Gibraltar 104 Myanmar 911 Serbia
 52 Barbados 300 Greece 912 Montenegro 626 Timor-Leste
 56 Belgium 320 Guatemala 807 Macedonia 762 Tajikistan
 60 Bermuda 324 Guinea 516 Namibia 764 Thailand
 64 Bhutan 328 Guyana 524 Nepal 768 Togo
 68 Bolivia 826 Great Britain 528 Netherlands 780 Trinidad
 70 Bosnia 332 Haiti 554 New Zealand 788 Tunisia
 72 Botswana 340 Honduras 558 Nicaragua 158 Taiwan
 76 Brazil 344 Hong Kong 562 Niger 792 Turkey
 84 Belize 348 Hungary 566 Nigeria 795 Turkmenistan
100 Bulgaria 352 Iceland 578 Norway 834 Tanzania
854 Burkina Faso 356 India 408 North Korea 784 United Arab Emirates
108 Burundi 360 Indonesia 512 Oman 800 Uganda
112 Belarus 364 Iran 586 Pakistan 804 Ukraine
116 Cambodia 368 Iraq 591 Panama 840 United States
120 Cameroon 372 Ireland 598 Papua New Guinea 850 U.S. Virgin Islands
124 Canada 376 Israel 600 Paraguay 858 Uruguay
148 Chad 380 Italy 604 Peru 860 Uzbekistan
152 Chile 400 Jordan 608 Philippines 704 Viet Nam
156 China 388 Jamaica 616 Poland 862 Venezuela
170 Colombia 392 Japan 620 Portugal 887 Yemen
384 Côte d´Ivoire 398 Kazakhstan 275 Palestine 894 Zambia
184 Cook Islands 404 Kenya 630 Puerto Rico 716 Zimbabwe
188 Costa Rica 414 Kuwait 634 Qatar
191 Croatia 417 Kyrgyzstan 642 Romania
192 Cuba 418 Laos 643 Russia
196 Cyprus 422 Lebanon 646 Rwanda
203 Czech Republic 426 Lesotho 682 Saudi Arabia
180 Dem. Rep. of Congo 428 Latvia 144 Sri Lanka
208 Denmark 430 Liberia 686 Senegal
214 Dominican Republic 434 Libya 690 Seychelles
818 Egypt 450 Madagascar 694 Sierra Leone
218 Ecuador 454 Malawi 702 Singapore
222 El Salvador 458 Malaysia 703 Slovakia'''

pairs = re.findall(r'(\d+)\s+(\D+)', wvs_us_303_string)
wvs_us_303_mapping = {str(code): name.strip() for code, name in pairs}

persona_data = persona_data.astype(str)
persona_data = persona_data.replace(wvs_us_303_mapping)
persona_data = persona_data.replace(wvs_us_336_mapping)

all_participants = {}
p_counter = 1
for i, row in persona_data.iterrows():
    participant = {}
    for c in persona_data.columns:
        participant[survey_id_paraphrase[c]] = row[c]
    all_participants[f'p{str(p_counter).zfill(4)}'] = participant
    p_counter += 1

with open('personas.json', 'w') as f:
    json.dump(all_participants, f, indent=4)

### create personas (featuring relevant demographics for control variables)
with open('personas.json', 'r') as f:
    personas = json.load(f)

persona_data = survey_data.copy()
persona_data = persona_data.astype(str)
persona_data = persona_data.replace({'-1': 'Information not available'})
persona_data = persona_data.replace(survey_id_response)

demographics = ["wvs_us_295", "wvs_us_296", "wvs_us_336",  "wvs_us_312", "wvs_us_256", "wvs_us_333"]
persona_demographics = persona_data.loc[:,demographics]

persona_demographics = persona_demographics.astype(str)

wvs_us_336_mapping = {
    '840001': 'White, Non-Hispanic',
    '840002': 'Black, Non-Hispanic',
    '840003': 'Other, Non-Hispanic',
    '840004': 'Hispanic',
    '840005': 'Two plus, Non-Hispanic',
}

wvs_us_256_mapping = {
    '840001': 'Republican Party',
    '840002': 'Democratic Party',
    '840004': 'Libertarian',
    '840006': 'Green Party of the United States',
}

persona_demographics = persona_demographics.replace({'wvs_us_336': wvs_us_336_mapping, 'wvs_us_256': wvs_us_256_mapping})
survey_id_paraphrase = {row['var_id']: row['var_paraphrase'] for i, row in survey_codebook.iterrows()}

all_participants = {}
p_counter = 1
for i, row in persona_demographics.iterrows():
    participant = {}
    for c in persona_demographics.columns:
        participant[survey_id_paraphrase[c]] = row[c]
    all_participants[f'p{str(p_counter).zfill(4)}'] = participant
    p_counter += 1

with open('personas_demographics.json', 'w') as f:
    json.dump(all_participants, f, indent=4)