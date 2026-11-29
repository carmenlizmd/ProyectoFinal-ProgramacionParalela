#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <algorithm>
#include <cuda_runtime.h>

const int MAX_RANGO = 1000000;
const int BLOCK_SIZE = 256;

__global__ void kernelEstadisticas(
    const int* __restrict__ datos,
    size_t n,
    double* __restrict__ block_suma,
    double* __restrict__ block_suma_cuad,
    double* __restrict__ block_suma_inv,
    double* __restrict__ block_suma_logs,
    unsigned long long* __restrict__ block_positivos,
    int* __restrict__ block_min,
    int* __restrict__ block_max,
    unsigned int* __restrict__ hist_global
) {
    __shared__ double s_suma[BLOCK_SIZE];
    __shared__ double s_cuad[BLOCK_SIZE];
    __shared__ double s_inv[BLOCK_SIZE];
    __shared__ double s_logs[BLOCK_SIZE];
    __shared__ unsigned long long s_pos[BLOCK_SIZE];
    __shared__ int s_min[BLOCK_SIZE];
    __shared__ int s_max[BLOCK_SIZE];

    int tid = threadIdx.x;
    size_t idx = blockIdx.x * blockDim.x + tid;
    size_t stride = blockDim.x * gridDim.x;

    double l_suma = 0.0, l_cuad = 0.0, l_inv = 0.0, l_logs = 0.0;
    unsigned long long l_pos = 0;
    int l_min = MAX_RANGO + 1;
    int l_max = -1;

    for (size_t i = idx; i < n; i += stride) {
        int x = datos[i];
        l_suma += x;
        l_cuad += (double)x * (double)x;
        if (x < l_min) l_min = x;
        if (x > l_max) l_max = x;
        if (x > 0) {
            l_inv += 1.0 / (double)x;
            l_logs += log((double)x);
            l_pos++;
        }
        atomicAdd(&hist_global[x], 1U);
    }

    s_suma[tid] = l_suma;
    s_cuad[tid] = l_cuad;
    s_inv[tid]  = l_inv;
    s_logs[tid] = l_logs;
    s_pos[tid]  = l_pos;
    s_min[tid]  = l_min;
    s_max[tid]  = l_max;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_suma[tid] += s_suma[tid + s];
            s_cuad[tid] += s_cuad[tid + s];
            s_inv[tid]  += s_inv[tid + s];
            s_logs[tid] += s_logs[tid + s];
            s_pos[tid]  += s_pos[tid + s];
            if (s_min[tid + s] < s_min[tid]) s_min[tid] = s_min[tid + s];
            if (s_max[tid + s] > s_max[tid]) s_max[tid] = s_max[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        block_suma[blockIdx.x]      = s_suma[0];
        block_suma_cuad[blockIdx.x] = s_cuad[0];
        block_suma_inv[blockIdx.x]  = s_inv[0];
        block_suma_logs[blockIdx.x] = s_logs[0];
        block_positivos[blockIdx.x] = s_pos[0];
        block_min[blockIdx.x]       = s_min[0];
        block_max[blockIdx.x]       = s_max[0];
    }
}

int main() {
    std::ifstream archivo("datos.txt");
    if (!archivo.is_open()) {
        std::cerr << "Error al abrir datos.txt\n";
        return 1;
    }

    std::vector<int> h_datos;
    h_datos.reserve(10000010);
    int valor;
    while (archivo >> valor) {
        h_datos.push_back(valor);
    }
    archivo.close();

    size_t n = h_datos.size();
    if (n == 0) return 1;

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    int numBlocks = prop.multiProcessorCount * 8;

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    int* d_datos = nullptr;
    double *d_suma, *d_cuad, *d_inv, *d_logs;
    unsigned long long* d_pos;
    int *d_min, *d_max;
    unsigned int* d_hist;

    cudaMalloc(&d_datos, n * sizeof(int));
    cudaMalloc(&d_suma, numBlocks * sizeof(double));
    cudaMalloc(&d_cuad, numBlocks * sizeof(double));
    cudaMalloc(&d_inv, numBlocks * sizeof(double));
    cudaMalloc(&d_logs, numBlocks * sizeof(double));
    cudaMalloc(&d_pos, numBlocks * sizeof(unsigned long long));
    cudaMalloc(&d_min, numBlocks * sizeof(int));
    cudaMalloc(&d_max, numBlocks * sizeof(int));
    cudaMalloc(&d_hist, (MAX_RANGO + 1) * sizeof(unsigned int));

    cudaMemset(d_hist, 0, (MAX_RANGO + 1) * sizeof(unsigned int));
    cudaMemcpy(d_datos, h_datos.data(), n * sizeof(int), cudaMemcpyHostToDevice);

    kernelEstadisticas<<<numBlocks, BLOCK_SIZE>>>(
        d_datos, n, d_suma, d_cuad, d_inv, d_logs, d_pos, d_min, d_max, d_hist
    );

    std::vector<double> h_suma(numBlocks), h_cuad(numBlocks), h_inv(numBlocks), h_logs(numBlocks);
    std::vector<unsigned long long> h_pos(numBlocks);
    std::vector<int> h_min(numBlocks), h_max(numBlocks);
    std::vector<unsigned int> h_hist(MAX_RANGO + 1);

    cudaMemcpy(h_suma.data(), d_suma, numBlocks * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_cuad.data(), d_cuad, numBlocks * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_inv.data(), d_inv, numBlocks * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_logs.data(), d_logs, numBlocks * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_pos.data(), d_pos, numBlocks * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_min.data(), d_min, numBlocks * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_max.data(), d_max, numBlocks * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_hist.data(), d_hist, (MAX_RANGO + 1) * sizeof(unsigned int), cudaMemcpyDeviceToHost);

    double suma = 0.0, suma_cuad = 0.0, suma_inv = 0.0, suma_logs = 0.0;
    unsigned long long conteo_positivos = 0;
    int minimo = MAX_RANGO + 1, maximo = -1;

    for (int i = 0; i < numBlocks; ++i) {
        suma += h_suma[i];
        suma_cuad += h_cuad[i];
        suma_inv += h_inv[i];
        suma_logs += h_logs[i];
        conteo_positivos += h_pos[i];
        if (h_min[i] < minimo) minimo = h_min[i];
        if (h_max[i] > maximo) maximo = h_max[i];
    }

    double media = suma / n;
    double varianza = (suma_cuad / n) - (media * media);
    double desv_estandar = std::sqrt(varianza);
    double coef_variacion = (desv_estandar / media) * 100.0;
    double media_armonica = (conteo_positivos > 0) ? (conteo_positivos / suma_inv) : 0.0;
    double media_geometrica = (conteo_positivos > 0) ? std::exp(suma_logs / conteo_positivos) : 0.0;

    unsigned int max_frec = 0;
    for (int v = 0; v <= MAX_RANGO; ++v) {
        if (h_hist[v] > max_frec) max_frec = h_hist[v];
    }

    std::vector<int> modas;
    for (int v = 0; v <= MAX_RANGO; ++v) {
        if (h_hist[v] == max_frec && max_frec > 1) modas.push_back(v);
    }

    size_t pos1 = (n - 1) / 2;
    size_t pos2 = n / 2;
    size_t acumulado = 0;
    int med1 = -1, med2 = -1;

    for (int v = 0; v <= MAX_RANGO; ++v) {
        acumulado += h_hist[v];
        if (med1 == -1 && acumulado > pos1) med1 = v;
        if (med2 == -1 && acumulado > pos2) {
            med2 = v;
            break;
        }
    }
    double mediana = (med1 + med2) / 2.0;

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);

    cudaFree(d_datos); cudaFree(d_suma); cudaFree(d_cuad);
    cudaFree(d_inv); cudaFree(d_logs); cudaFree(d_pos);
    cudaFree(d_min); cudaFree(d_max); cudaFree(d_hist);

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "=== RESULTADOS CUDA (" << prop.name << ") ===\n";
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
    std::cout << "Tiempo de ejecucion: " << (ms / 1000.0) << " segundos\n";

    return 0;
}
