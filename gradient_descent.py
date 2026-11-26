
import sympy as sp
import numpy as np
from numpy.random import rand
import matplotlib.pyplot as pyplot

# variável simbólica
x = sp.symbols('x')

# função objetivo
f = (x-5)**2

# calcula automaticamente a derivada
df = sp.diff(f, x)

# converte as expressões simbólicas em funções numéricas
objective = sp.lambdify(x, f, 'numpy')
derivative = sp.lambdify(x, df, 'numpy')

# algoritmo de descida do gradiente
def gradient_descent(objective, derivative, bounds, n_iter, step_size):
    # gera um ponto inicial
    solution = bounds[:, 0] + rand(len(bounds)) * (bounds[:, 1] - bounds[:, 0])

    # listas para armazenar as soluções e seus scores
    solutions = []
    scores = []

    # executa a descida do gradiente
    for i in range(n_iter):
        # calcula o gradiente
        gradient = derivative(solution[0])

        # atualiza a solução
        solution = solution - step_size * gradient

        # avalia a função objetivo
        solution_eval = objective(solution[0])

        # armazena a solução e seu score
        solutions.append(solution[0])
        scores.append(solution_eval)

        # exibe o progresso
        print(f'>{i} f({solution[0]:.5f}) = {solution_eval:.5f}')

    return solutions, scores


# define o intervalo da variável
bounds = np.array([[-10.0, 10.0]])

# define o número de iterações
n_iter = 30

# define a taxa de aprendizagem
step_size = 0.1

# executa a descida do gradiente
solutions, scores = gradient_descent(
    objective, derivative, bounds, n_iter, step_size
)

# cria os pontos para plotar a função objetivo
inputs = np.arange(bounds[0, 0], bounds[0, 1], 0.1)
results = objective(inputs)

# cria o gráfico da função objetivo
pyplot.plot(inputs, results)

# plota as soluções encontradas
pyplot.plot(solutions, scores, '.-', color='red')

# mostra o gráfico
pyplot.show()
