# Política de depreciação

Este documento define como o `tucoopy` (Python) lida com mudanças de API.

## Objetivo

- Evitar "drift" e refactors repetidos.
- Dar previsibilidade para usuários e para a documentação.

## Versões `0.x`

O projeto está em fase Alpha (`0.x`):

- Mudanças quebrando API ainda podem acontecer.
- Mesmo assim, tentamos **depreciar antes de remover** quando isso não custar caro.

## Processo recomendado (quando possível)

1. **Marcar como deprecated**
   - Documentar no changelog.
   - Atualizar docs (página de referência, exemplos).
2. **Emitir aviso**
   - Usar `DeprecationWarning` (ou exceção específica) apenas quando fizer sentido.
3. **Remover**
   - Preferência: remover no próximo "minor" (ex.: `0.2.0`), ou no máximo em `+2` releases.

## Arquivos "fantasma" e duplicados

Arquivos vazios (ou com `# apagar`) não devem permanecer:

- Preferir **remover de fato**.
- Se não for possível remover (restrições de ambiente), manter um módulo que:
  - falhe no import com erro explícito, e
  - explique o replacement (novo caminho/camada source-of-truth).

## Compatibilidade com JS

Compatibilidade deve ser mantida no **contrato JSON** (`tucoopy.io.schema`), não por shims/aliases de módulo.

