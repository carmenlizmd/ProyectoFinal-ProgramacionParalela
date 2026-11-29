#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <algorithm>
#include <omp.h>

const int MAX_RANGO = 1000000;

int main() {
    std::ifstream archivo("datos.txt");
    if (!archivo.is_open()) {
        std::cerr << "Error al abrir datos.txt\n";
        return 1;
    }

    std::vector<int> datos;
    datos.reserve(10000010);
    int valor;
    while (archivo >> valor) {
        datos.push_back(valor);
    }
    archivo.close();

    size_t n = datos.size();
    if (n == 0) return 1;

    int num_nucleos = omp_get_num_procs();
    int num_hilos = std::max(4, num_nucleos);
    omp_set_num_threads(num_hilos);

    double inicio = omp_get_wtime();

    double suma = 0.0;
    double suma_cuadrados = 0.0;
    double suma_inversos = 0.0;
    double suma_logs = 0.0;
    size_t conteo_positivos = 0;

    int minimo = MAX_RANGO + 1;
    int maximo = -1;

    std::vector<size_t> frecuencias_globales(MAX_RANGO + 1, 0);

    #pragma omp parallel reduction(+:suma, suma_cuadrados, suma_inversos, suma_logs, conteo_positivos) \
                         reduction(min:minimo) reduction(max:maximo)
    {
        std::vector<size_t> freq_local(MAX_RANGO + 1, 0);

        #pragma omp for schedule(static)
        for (size_t i = 0; i < n; ++i) {
            int x = datos[i];
            suma += x;
            suma_cuadrados += static_cast<double>(x) * x;

            if (x < minimo) minimo = x;
            if (x > maximo) maximo = x;

            if (x > 0) {
                suma_inversos += 1.0 / x;
                suma_logs += std::log(static_cast<double>(x));
                conteo_positivos++;
            }

            freq_local[x]++;
        }

        #pragma omp critical
        {
            for (int v = 0; v <= MAX_RANGO; ++v) {
                frecuencias_globales[v] += freq_local[v];
            }
        }
    }

    double media = suma / n;
    double varianza = (suma_cuadrados / n) - (media * media);
    double desv_estandar = std::sqrt(varianza);
    double coef_variacion = (desv_estandar / media) * 100.0;
    double media_armonica = (conteo_positivos > 0) ? (conteo_positivos / suma_inversos) : 0.0;
    double media_geometrica = (conteo_positivos > 0) ? std::exp(suma_logs / conteo_positivos) : 0.0;

    size_t max_frec = 0;
    #pragma omp parallel for reduction(max:max_frec)
    for (int v = 0; v <= MAX_RANGO; ++v) {
        if (frecuencias_globales[v] > max_frec) {
            max_frec = frecuencias_globales[v];
        }
    }

    std::vector<int> modas;
    for (int v = 0; v <= MAX_RANGO; ++v) {
        if (frecuencias_globales[v] == max_frec && max_frec > 1) {
            modas.push_back(v);
        }
    }

    size_t pos1 = (n - 1) / 2;
    size_t pos2 = n / 2;
    size_t acumulado = 0;
    int med1 = -1, med2 = -1;

    for (int v = 0; v <= MAX_RANGO; ++v) {
        acumulado += frecuencias_globales[v];
        if (med1 == -1 && acumulado > pos1) med1 = v;
        if (med2 == -1 && acumulado > pos2) {
            med2 = v;
            break;
        }
    }
    double mediana = (med1 + med2) / 2.0;

    double fin = omp_get_wtime();

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "=== RESULTADOS OPENMP (" << num_hilos << " hilos / " << num_nucleos << " nucleos) ===\n";
    std::cout << "Total de elementos:  " << n << "\n";
    std::cout << "Media:               " << media << "\n";
    std::cout << "Mediana:             " << mediana << "\n";
    std::cout << "Moda(s) (frec=" << max_frec << "):   ";
    for (size_t i = 0; i < std::min<size_t>(modas.size(), 10); ++i)
        std::cout << modas[i] << (i + 1 < modas.size() ? ", " : "");
    if (modas.size() > 10) std::cout << "... (" << modas.size() << " modas)";
    std::cout << "\n";
    std::cout << "Desviacion estandar: " << desv_estandar << "\n";
    std::cout << "Varianza:            " << varianza << "\n";
    std::cout << "Valor maximo:        " << maximo << "\n";
    std::cout << "Valor minimo:        " << minimo << "\n";
    std::cout << "Coef. de variacion:  " << coef_variacion << " %\n";
    std::cout << "Media armonica:      " << media_armonica << "\n";
    std::cout << "Media geometrica:    " << media_geometrica << "\n";
    std::cout << std::setprecision(6);
    std::cout << "Tiempo de ejecucion: " << (fin - inicio) << " segundos\n";

    return 0;
}
