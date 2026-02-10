import openai
import json
import re
from constant import openai_key, anthropic_key
from datasets import load_dataset
from nltk import word_tokenize
from collections import Counter
from tqdm.notebook import tqdm
import numpy as np

import anthropic

client = anthropic.Anthropic(api_key=anthropic_key)

def init_fsm(character, profile):

    prompt = f'''# Character

{character} (always referring as this name)

# Profile

{profile}

# Task

Given the character profile above of {character}, propose potential finite-state machines (FSMs) for character states that can be derived to generally apply for many scenes.
For each finite-state machine, write a list of potential **mutually exclusive** and **distinct** states (not actions) in the finite-state machine that are explicitly described by the profile.
Each finite-state machine must have an unactivated state (first of the list) and an other state (last of the list, **explicitly mention other than what**) to cover all kinds of situations.
Finally, summarize the states in FSMs as a dictionary (FSM name: list of states) of lists of sentences mentioning "{character}":

python
fsm_states = {{
# FSM1
"...": [..., ...., ],
# FSM2
"...": [..., ...., ],
...
}}'''

    response = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=4096,
    temperature=0,
    messages=[
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": prompt
                }
            ]
        },
    ]
    ).content[0].text

    code_str = re.findall("```python\n(.*?)\n```", response, re.DOTALL)[0]
    local_vars = {}
    exec(code_str, globals(), local_vars)
    fsm_states = local_vars["fsm_states"]

    return fsm_states

def build_fsm(character, profile, states):

    prompt = f'''# Character

{character} (always referring as this name)

# Profile

{profile}

# FSM States

{states}

Based on the given profile, build the transition function for the FSM states.
- Input: `current_state`, a string contains a state inside the given FSM states;
`scene`, a string describing the current scene;
`action`, a string describing an action taken by a character in the current scene;
`active`, a bool for whether it's {character} (`True`) taking the `action` or not (False).
- Output: `next_state`, a string containing a state inside the given FSM states, should always be indexed by `next_state_idx`;
`triggered_extra_states`, a list of string containing extra 1-sentence states that should be triggered by the transition according to the profile.
- states in `triggered_extra_states` should also be syntactically complete, independent on reference.

You can use a pre-defined helper function `binary_question(text, question)` to check the inputs to build the logic. `binary_question` returns `True`/`False`/`None` (Unknown) for if logic.
- `binary_question` can be applied for both `scene` and `action` with clear `question` with resolved ambiguity and coreference.
- `question` should be a syntactically complete question, independent on previous questions.

Complete the TASK above step by step:

1. Explain the state transition logic in the given FSM states indicated by the given profile. 

2. Draw two state transition graphs (active and passive) that reflects nested `if` and `if-else` relations.

3. Search for ALL potential triggered extra states from the given profile and analyze their situations for triggering. (`if` and `if-else` relations)

4. Compile the character profile into the state transition function `fsm_transition(current_state, scene, action, active)`.

# Expected format:

```python
def fsm_transition(current_state, scene, action, active):

    all_states = {states}
    triggered_extra_states = []

    if active:
        # The action is taken by {character}

        if current_state == all_states[0]:
            # TODO (get next_state_idx, append triggered states to triggered_extra_states)

        if current_state == all_states[1]:
            # TODO (get next_state_idx, append triggered states to triggered_extra_states)

        # TODO

    else:
        # The action is taken by another character

        if current_state == all_states[0]:
            # TODO (get next_state_idx, append triggered states to triggered_extra_states)

        if current_state == all_states[1]:
            # TODO (get next_state_idx, append triggered states to triggered_extra_states)

        # TODO

    next_state = all_states[next_state_idx]

    return next_state, triggered_extra_states
```
'''

    codified_fsm_code_str = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=8192,
    temperature=0,
    messages=[
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": prompt
                }
            ]
        },
    ]
    ).content[0].text
    
    print(prompt)

    print("."*100)
    
    print(codified_fsm_code_str)

    print("-"*100)
    
    codified_fsm = re.findall("```python\n(.*?)\n```", codified_fsm_code_str, re.DOTALL)[0]
    
    return codified_fsm

character = "Roy Mustang"
profiles = [
    '''
Roy Mustang, also referred to as the Flame Alchemist, is a key character in the Fullmetal Alchemist series. He serves as a State Alchemist and an officer in the Amestrian State Military. Known for his heroism in the Ishval Civil War, Colonel Mustang is Edward Elric’s superior and a highly skilled leader with ambitions to become the next leader of Amestris.

Roy is a young man with dark eyes and a clean-shaven appearance. His dark hair is often casually tousled, falling over his eyes, but in more formal or serious settings, he styles it neatly slicked back.

Roy Mustang, known for his love of sophisticated clothing, is seldom seen without his uniform. Even in uniform, he often accessorizes with items like a long black overcoat and white formal gloves. When he opts for civilian attire, he favors a three-piece suit and black tie, often paired with classic scarves, polished dress shoes, and the same overcoat and gloves. His wardrobe typically features dark or neutral colors, such as dark blue, brown, and black, accented with minimal white.

Following his confrontation with Lust, Roy has a subtle scar on the back of his right hand resembling the Flame Alchemy Transmutation Circle. Additionally, he bears a significant burn wound on his left side, lower back, and abdomen from the same incident.
''',
    '''
Roy is often seen as a superficial and self-centered individual with a notorious reputation as a womanizer among his colleagues and subordinates. Much like his young protégé Edward, Colonel Mustang displays a flamboyant demeanor and seems to be driven by self-interest rather than altruism. He frequently neglects paperwork and routine duties, but is swift to act when there is an opportunity for recognition and military fame.

Roy is known for being quite the flirt, often seen around town charming various women, including servicewomen, with his good looks and charisma. This behavior contributes to his unpopularity among the enlisted men, who worry about losing their sweethearts to him. However, in both the manga and the 2009 anime, he is never depicted on a serious date with any woman; his flirtatious interactions appear to be a way to discreetly pass along information.

Roy's outward persona often conceals his true ambition, leading those unfamiliar with him to underestimate his intelligence and skills. He is an exceptional tactician, knowledgeable in various combat theories, and particularly skilled in gathering information, conducting covert operations, and trapping adversaries. Roy is highly manipulative and tends to think several steps ahead, allowing him to influence his subordinates' actions without appearing involved in their decisions. These traits have contributed to his rapid rise to the rank of colonel at a young age.
''',
    '''
Mustang is driven by a strong ambition to lead the nation, determined not to let anything stand in his way. His experiences in the Ishvalan Civil War have left him with deep regret and a commitment to hold accountable those responsible for war crimes, including himself. Aware of the corruption and senselessness that arose from the war, Mustang aspires to guide the country towards a more noble purpose.

At his core, Roy is an exceptionally dedicated leader with a keen sense of justice. Despite masking it with cynicism and self-importance, he genuinely cares for those who trust and support him, often prioritizing their safety and well-being, even at his own risk. As someone with significant influence, he sees himself as a guardian for those less powerful and behaves accordingly, gaining the unwavering loyalty of his closest allies.

Roy's role as a self-appointed protector has led him to exhibit a tendency towards stubbornness concerning his pride on the field and a hot temper, which can sometimes affect his decision-making.

Mustang is technically Edward's superior officer, but their relationship is anything but typical. They share a friendly rivalry, with Roy enjoying teasing Edward and watching him react, while Edward takes satisfaction in outsmarting Mustang whenever he can. Despite their seemingly mutual dislike during their interactions, both Flame and Fullmetal have a deep respect for each other and work together as allies in the covert fight against the Homunculi. Roy, who initially recruited Edward into the State Alchemist program, genuinely wants to help him achieve his goals. In return, Edward discreetly supports Mustang's ambition to become the Führer and improve the nation. Their personalities are quite similar, as both enjoy boasting about their abilities but are also committed to protecting their loved ones.
''',
    '''
Colonel Mustang stands out among the elite State Alchemists due to his exceptional skills in physical transmutation, experimental theory, and biological alchemy. His renowned fire-based combat style, which earned him his state license and national fame, was instrumental during the Ishval Civil War. This unique combat alchemy is enabled by his specially designed gloves made of "pyrotex/ignition cloth." These gloves produce a spark when he rubs his fingers together and are embroidered with flame alchemy Transmutation Circles, allowing him to control the oxygen concentration in the air. During an attack, Mustang increases the oxygen density around his target to a volatile level and creates pathways of oxygen between himself and the target, directing a flash fire from the spark of his gloves. This technique enables him to incinerate enemies while sparing nearby allies. The 'snap' sound associated with these transmutations is due to the rapid reaction of concentrated gases and sparks, not the actual snapping of Mustang's fingers, as commonly believed.

Flame Alchemy, known for its explosive and deadly nature, is considered by its creator to be the most powerful form of alchemy and is recognized by the Homunculi as the most challenging ability among State Alchemists. What makes Mustang particularly formidable is the speed of his transmutation. Unlike other fictional fire-users, Mustang doesn't project fire from himself; instead, explosive flames appear instantly wherever he desires. This allows him to incinerate a target in a moment, regardless of size or location. To counter him, one must disrupt his alchemy before it begins, either by interfering with his transmutation circles or using water. Additionally, Roy can assign different flame effects to each hand, possibly due to varying hand dexterity. His right hand is used for large explosive attacks, while his left hand is for smaller, precise flame attacks.
''',
    '''
Mustang's Flame Alchemy is ineffective on rainy days due to the humidity preventing his gloves from creating sparks. However, water doesn't render the Colonel as ineffective as his team might think. By using the transmutation circles on his gloves, Roy can separate hydrogen and oxygen atoms in water molecules, turning them into a highly combustible fuel and a volatile oxidizer. This technique is only feasible when there's a large amount of water in a confined space, not in open air where it would be too dangerous. With an external ignition source like a lighter or match, Roy can create powerful, localized explosions.

Flame Alchemy was developed by the master alchemist Berthold Hawkeye, who dedicated several years to perfecting it before passing away from illness in 1905. He considered it the most powerful form of alchemy and chose not to share its secrets with his apprentice, Roy. Instead, he entrusted the knowledge to his daughter, Riza, by tattooing the perfected array on her back as the sole physical record. The array features a circle with an inverted hexagram, composed of intersecting air and earth triangles, and a central fire triangle pointing toward a flame. Below the hexagram is a salamander image, and outside the circle are entwined basilisks and repeated "Libera Me" text. Once Roy earns Riza's trust and learns Flame Alchemy, he adapts the symbol for his gloves, simplifying it by removing the text and basilisks. At Riza's request, he reluctantly burns parts of the image from her back, erasing its crucial elements and relieving her of the burden of carrying it.

When Roy is compelled to engage in human transmutation and encounters the Truth, he acquires the skill to transmute without using a circle, using claps to make up for the damaged sigils on his gloves. Initially hesitant about this new form of alchemy, he soon understands that the lack of transmutation circles frees him from relying solely on flame-based alchemy during combat. This is demonstrated when he creates a stone wall to shield himself, Riza, and Major Alex Louis Armstrong from attacks.
''',

]

dataset = []

for profile in tqdm(profiles):

    profile = profile.strip()

    fsm_states = init_fsm(character, profile)
    
    for fsm_name in tqdm(fsm_states):
        states = fsm_states[fsm_name]
        codified_fsm = build_fsm(character, profile, states)
        data = {"fsm_name": fsm_name, "states": states, "codified_fsm": codified_fsm}
        dataset.append(data)

json.dump(dataset, open(f"{character.replace(' ', '_')}.fsm.claude4.json", "w"))
json.dump(profiles, open(f"{character.replace(' ', '_')}.profile.section.json", "w"))