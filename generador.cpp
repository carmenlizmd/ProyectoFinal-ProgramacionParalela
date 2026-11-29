#include <iostream>
#include <fstream>
#include <vector>
#include <random>
#include <omp.h>

int main() {
    const size_t N = 10000005;
    const int MIN_VAL = 0;
    const int MAX_VAL = 1000000;
    std::vector<int> datos(N);

    double t_inicio = omp_get_wtime();

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        std::mt19937 gen(12345 + tid);
        std::uniform_int_distribution<int> dist(MIN_VAL, MAX_VAL);

        #pragma omp for schedule(static)
        for (size_t i = 0; i < N; ++i) {
            datos[i] = dist(gen);
        }
    }

    double t_fin = omp_get_wtime();
    std::cout << "Datos generados en paralelo en " << (t_fin - t_inicio) << " s.\n";

    std::ofstream archivo("datos.txt");
    for (size_t i = 0; i < N; ++i) {
        archivo << datos[i] << (i + 1 == N ? "" : "\n");
    }
    archivo.close();
    std::cout << "Archivo 'datos.txt' guardado correctamente (" << N << " elementos).\n";
    return 0;
}
