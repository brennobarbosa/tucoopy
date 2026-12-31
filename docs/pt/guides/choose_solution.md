# Escolhendo uma solução

Comece pela pergunta que você quer responder.

| Pergunta | Use | Requer |
|---|---|---|
| Qual é a divisão justa segundo as contribuições? | `shapley_value` | - |
| Quais divisões nenhuma coalizão quer abandonar? | `Core` | - |
| O núcleo é vazio: o que chega mais perto? | `LeastCore` | LP |
| Qual divisão única minimiza as piores reclamações? | `nucleolus` | LP |
| O mesmo, contando também o que coalizões podem bloquear? | `modiclus` | LP |
| Um meio-termo entre o melhor caso e o mínimo garantido? | `tau_value` | jogo quase-balanceado |
| Igual incentivo para romper a grande coalizão? | `gately_point` | veja abaixo |
| Quem tem poder de voto? | `shapley_shubik_index`, `banzhaf_index` | jogo simples |

## O que lembrar

- O valor de Shapley sempre existe, mas pode ficar fora do núcleo.
- O nucleolus pertence ao núcleo sempre que o núcleo é não vazio.
- `tau_value` e `gately_point` lançam `InvalidGameError` quando a solução não está definida para
  o jogo, em vez de devolver um vetor sem sentido.
- Com muitos jogadores, prefira estimativas por amostragem: veja
  [Trabalhando com jogos grandes](large_games.md).
- Métodos de LP precisam de um backend: veja [Backends de LP](lp_backends.md).
