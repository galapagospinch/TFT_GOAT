"""Pin : EQUIP n'est légal que si l'action a un effet (paire de composants avec recette).

Bug trouvé en entraînant l'encodeur attention : avec une paire sans recette (ex. BF+BF dans le
contenu synthétique), EQUIP restait légal mais `_equip` ne faisait rien -> une policy greedy
(et le bot scripté, qui priorise EQUIP) bouclait sur EQUIP jusqu'au cap de planification.
"""

from __future__ import annotations

from tft_goat.env.actions import EQUIP, apply_action, legal_mask
from tft_goat.env.state import BoardUnit
from tft_goat.env.tft_env import TftEnv


def _setup(sample_content, comps):
    env = TftEnv(set_content=sample_content)
    env.reset(seed=0)
    st = env._state
    p = st.players["player_0"]
    p.augment_offer = []
    p.god_offer = []
    p.passed = False
    p.board = [BoardUnit("c1", 1, on_board=True)]
    p.components = list(comps)
    return st, p


def test_equip_illegal_without_recipe(sample_content):
    # Le contenu synthétique donne désormais une recette à TOUTE paire (comme le vrai TFT) :
    # on retire la recette BF+BF pour reproduire une paire sans recette (patch distinct : les
    # recettes sont mises en cache par `content.patch`, cf. env/items.py).
    items = {k: v for k, v in sample_content.items.items() if k != "it_bf_bf"}
    content = sample_content.model_copy(update={"items": items, "patch": "test-no-bfbf"})
    st, p = _setup(content, ["cmp_bf", "cmp_bf"])
    assert not legal_mask(st, p)[EQUIP]


def test_equip_legal_with_recipe_and_has_effect(sample_content):
    st, p = _setup(sample_content, ["cmp_bf", "cmp_bow"])
    assert legal_mask(st, p)[EQUIP]
    apply_action(st, p, EQUIP)
    assert p.board[0].items == 1 and p.components == []
