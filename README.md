# dio.python
Desafios em python do curso dio.ai.bradesco

Ao final da aula de python foi proposto um desafio para executar um script python capaz de detectar anomalias em datasets desbalanceados, neste caso, fraudes na utilização de cartão de crédito num arquivo disponivel publicamente.
O Objetivo é utilizar várias abordagens e conseguir o melhor resultado.

Após um bom estudo sobre python e estatística que estava bem cru, consegui com muito esforço atingir um resultado, creio que satisfatório para um iniciante.

Tenho um SBC (orange pi3B) para projetos e resolvi colocar nele o code-server e o jupyter notebook para a realização dessas atividades. Apesar de lentos, posso deixá-lo rodando direto. ;)

Tive dificuldades em compreender as teorias então tive que assistir às aulas diversas vezes, além de outras pesquisas sobre o tema, conjugado com explicações com IA.
Como a propposta era testar outras possibilidades, então fui procurar outras combinações de parâmetros que pudesse alcançar o melhor resultado.
Segue neste repositório o código testado.

Ao executar esse script estava preocupado com a performance pelo fato do arquivo de dataset ter mais de 60MB promovi uma redução transformando todos os campos que tinham possibilidades de se reduzir ao mínimo o uso da memória.
Outro motivo para a redução foi a utilização de um SBC Orange Pi 3B como servidor para o jupyter Notebook e code-cerver
