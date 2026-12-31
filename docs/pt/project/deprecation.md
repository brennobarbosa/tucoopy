# Política de depreciação

Esta página explica como o `tucoopy` lida com mudanças que afetam quem já usa a biblioteca. O objetivo é que essas mudanças sejam previsíveis, bem documentadas e não se acumulem no código.

## Versões `0.x`

O projeto ainda está em fase alfa, e por isso mudanças incompatíveis podem acontecer entre uma versão e outra. Mesmo assim, procuramos **avisar antes de remover** um recurso sempre que isso não for custoso demais.

## Como um recurso é removido

Sempre que possível, a remoção segue três passos:

1. **Anunciar.** A mudança é registrada no changelog, e a documentação passa a indicar o que usar no lugar.
2. **Avisar no código.** Quando fizer sentido, o recurso emite um `DeprecationWarning` ao ser usado.
3. **Remover.** O recurso é retirado de preferência na versão menor seguinte (por exemplo, `0.2.0`) e no máximo duas versões depois.

Quando não for possível avisar com antecedência, o changelog da versão deve explicar como atualizar o código.

## Sem apelidos para nomes antigos

Depois que um recurso muda de lugar, não mantemos o caminho antigo funcionando por meio de apelidos ou módulos intermediários. Eles parecem ajudar, mas fazem com que o mesmo recurso tenha vários endereços.

Pelo mesmo motivo, arquivos vazios ou marcados com `# apagar` devem ser de fato removidos. Se alguma restrição impedir a remoção, o módulo deve falhar ao ser importado, com uma mensagem que informe o novo caminho.

## Compatibilidade com o projeto em JavaScript

A compatibilidade com o `tucoopjs` é garantida pelo **formato JSON** (`tucoopy.io.schema`), e não pelos nomes dos módulos em Python.
