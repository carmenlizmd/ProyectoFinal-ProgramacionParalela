#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <algorithm>
#include <mpi.h>

const int MAX_RANGO = 1000000;

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size < 2) {
        if (rank == 0)
            std::cerr << "Error: Se requieren al menos 2 procesos.\n";
        MPI_Finalize();
        return 1;
    }

    std::vector<int> datos;
    size_t n = 0;

    if (rank == 0) {
        std::ifstream archivo("datos.txt");
        if (!archivo.is_open()) {
            std::cerr << "Error al abrir datos.txt\n";
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        datos.reserve(10000010);
        int valor;
        while (archivo >> valor) {
            datos.push_back(valor);
        }
        archivo.close();
        n = datos.size();
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double inicio = MPI_Wtime();

    MPI_Bcast(&n, 1, MPI_UNSIGNED_LONG, 0, MPI_COMM_WORLD);

    int num_workers = size - 1;
    std::vector<int> sendcounts(size, 0);
    std::vector<int> displs(size, 0);

    size_t base = n / num_workers;
    size_t resto = n % num_workers;
    int offset = 0;

    for (int r = 1; r < size; ++r) {
        sendcounts[r] = static_cast<int>(base + (static_cast<size_t>(r - 1) < resto ? 1 : 0));
        displs[r] = offset;
        offset += sendcounts[r];
    }

    int local_n = sendcounts[rank];
    std::vector<int> local_datos(local_n);

    MPI_Scatterv(
        rank == 0 ? datos.data() : nullptr,
        sendcounts.data(),
        displs.data(),
        MPI_INT,
        local_n > 0 ? local_datos.data() : nullptr,
        local_n,
        MPI_INT,
        0,
        MPI_COMM_WORLD
    );

    double local_suma = 0.0;
    double local_suma_cuad = 0.0;
    double local_suma_inv = 0.0;
    double local_suma_logs = 0.0;
    unsigned long local_positivos = 0;
    int local_min = MAX_RANGO + 1;
    int local_max = -1;
    std::vector<unsigned long> local_freq(MAX_RANGO + 1, 0);

    if (rank > 0) {
        for (int i = 0; i < local_n; ++i) {
            int x = local_datos[i];
            local_suma += x;
            local_suma_cuad += static_cast<double>(x) * x;
            if (x < local_min) local_min = x;
            if (x > local_max) local_max = x;
            if (x > 0) {
                local_suma_inv += 1.0 / x;
                local_suma_logs += std::log(static_cast<double>(x));
                local_positivos++;
            }
            local_freq[x]++;
        }
    }

    double global_suma = 0.0, global_suma_cuad = 0.0, global_suma_inv = 0.0, global_suma_logs = 0.0;
    unsigned long global_positivos = 0;
    int global_min = MAX_RANGO + 1, global_max = -1;
    std::vector<unsigned long> global_freq;
    if (rank == 0) global_freq.resize(MAX_RANGO + 1, 0);

    MPI_Reduce(&local_suma, &global_suma, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_suma_cuad, &global_suma_cuad, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_suma_inv, &global_suma_inv, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_suma_logs, &global_suma_logs, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_positivos, &global_positivos, 1, MPI_UNSIGNED_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_min, &global_min, 1, MPI_INT, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_max, &global_max, 1, MPI_INT, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(local_freq.data(), rank == 0 ? global_freq.data() : nullptr,
               MAX_RANGO + 1, MPI_UNSIGNED_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double media = global_suma / n;
        double varianza = (global_suma_cuad / n) - (media * media);
        double desv_estandar = std::sqrt(varianza);
        double coef_variacion = (desv_estandar / media) * 100.0;
        double media_armonica = (global_positivos > 0) ? (global_positivos / global_suma_inv) : 0.0;
        double media_geometrica = (global_positivos > 0) ? std::exp(global_suma_logs / global_positivos) : 0.0;

        unsigned long max_frec = 0;
        for (int v = 0; v <= MAX_RANGO; ++v) {
            if (global_freq[v] > max_frec) max_frec = global_freq[v];
        }

        std::vector<int> modas;
        for (int v = 0; v <= MAX_RANGO; ++v) {
            if (global_freq[v] == max_frec && max_frec > 1) modas.push_back(v);
        }

        size_t pos1 = (n - 1) / 2;
        size_t pos2 = n / 2;
        size_t acumulado = 0;
        int med1 = -1, med2 = -1;

        for (int v = 0; v <= MAX_RANGO; ++v) {
            acumulado += global_freq[v];
            if (med1 == -1 && acumulado > pos1) med1 = v;
            if (med2 == -1 && acumulado > pos2) {
                med2 = v;
                break;
            }
        }
        double mediana = (med1 + med2) / 2.0;

        double fin = MPI_Wtime();

        std::cout << std::fixed << std::setprecision(4);
        std::cout << "=== RESULTADOS MPI (" << num_workers << " nodos trabajadores en red) ===\n";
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
        std::cout << "Valor maximo:        " << global_max << "\n";
        std::cout << "Valor minimo:        " << global_min << "\n";
        std::cout << "Coef. de variacion:  " << coef_variacion << " %\n";
        std::cout << "Media armonica:      " << media_armonica << "\n";
        std::cout << "Media geometrica:    " << media_geometrica << "\n";
        std::cout << std::setprecision(6);
        std::cout << "Tiempo de ejecucion: " << (fin - inicio) << " segundos\n";
    }

    MPI_Finalize();
    return 0;
}
