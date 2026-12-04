#include <math.h>
#include <stddef.h>
#include <stdint.h>

__device__ __forceinline__ bool controls_match(
    size_t basis,
    const unsigned long long* controls,
    size_t offset,
    size_t count
) {
    for (size_t i = 0; i < count; ++i) {
        const unsigned long long control = controls[offset + i];
        const unsigned int qubit = static_cast<unsigned int>(control >> 1);
        const bool expected = (control & 1ULL) != 0ULL;
        const bool actual = ((basis >> qubit) & 1ULL) != 0ULL;
        if (actual != expected) {
            return false;
        }
    }
    return true;
}

extern "C" __global__ void apply_gate(
    double* state,
    size_t dimension,
    unsigned int gate,
    unsigned int target0,
    unsigned int target1,
    double theta,
    const unsigned long long* controls,
    size_t control_offset,
    size_t control_count
) {
    const size_t first = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    for (size_t basis = first; basis < dimension; basis += stride) {
        if (gate == 12U) { // CZ
            const bool targets_set =
                ((basis >> target0) & 1ULL) != 0ULL &&
                ((basis >> target1) & 1ULL) != 0ULL;
            if (targets_set && controls_match(basis, controls, control_offset, control_count)) {
                state[2 * basis] = -state[2 * basis];
                state[2 * basis + 1] = -state[2 * basis + 1];
            }
            continue;
        }

        if (gate == 13U) { // SWAP
            const bool first_zero = ((basis >> target0) & 1ULL) == 0ULL;
            const bool second_one = ((basis >> target1) & 1ULL) != 0ULL;
            if (first_zero && second_one &&
                controls_match(basis, controls, control_offset, control_count)) {
                const size_t other = basis ^ (1ULL << target0) ^ (1ULL << target1);
                const double real = state[2 * basis];
                const double imag = state[2 * basis + 1];
                state[2 * basis] = state[2 * other];
                state[2 * basis + 1] = state[2 * other + 1];
                state[2 * other] = real;
                state[2 * other + 1] = imag;
            }
            continue;
        }

        const size_t mask = 1ULL << target0;
        if ((basis & mask) != 0ULL ||
            !controls_match(basis, controls, control_offset, control_count)) {
            continue;
        }

        const size_t other = basis | mask;
        const double a_re = state[2 * basis];
        const double a_im = state[2 * basis + 1];
        const double b_re = state[2 * other];
        const double b_im = state[2 * other + 1];
        double n0_re = a_re;
        double n0_im = a_im;
        double n1_re = b_re;
        double n1_im = b_im;

        switch (gate) {
            case 0U: // I
                break;
            case 1U: // X
                n0_re = b_re; n0_im = b_im;
                n1_re = a_re; n1_im = a_im;
                break;
            case 2U: // Y
                n0_re = b_im; n0_im = -b_re;
                n1_re = -a_im; n1_im = a_re;
                break;
            case 3U: // Z
                n1_re = -b_re; n1_im = -b_im;
                break;
            case 4U: { // H
                const double scale = 0.707106781186547524400844362104849039;
                n0_re = (a_re + b_re) * scale;
                n0_im = (a_im + b_im) * scale;
                n1_re = (a_re - b_re) * scale;
                n1_im = (a_im - b_im) * scale;
                break;
            }
            case 5U: // S
                n1_re = -b_im; n1_im = b_re;
                break;
            case 6U: // Sdg
                n1_re = b_im; n1_im = -b_re;
                break;
            case 7U: // T
            case 8U: { // Tdg
                const double angle = (gate == 7U ? 1.0 : -1.0) * 0.785398163397448309615660845819875721;
                const double cosine = cos(angle);
                const double sine = sin(angle);
                n1_re = b_re * cosine - b_im * sine;
                n1_im = b_re * sine + b_im * cosine;
                break;
            }
            case 9U: { // Rx
                const double cosine = cos(theta * 0.5);
                const double sine = sin(theta * 0.5);
                n0_re = cosine * a_re + sine * b_im;
                n0_im = cosine * a_im - sine * b_re;
                n1_re = sine * a_im + cosine * b_re;
                n1_im = -sine * a_re + cosine * b_im;
                break;
            }
            case 10U: { // Ry
                const double cosine = cos(theta * 0.5);
                const double sine = sin(theta * 0.5);
                n0_re = cosine * a_re - sine * b_re;
                n0_im = cosine * a_im - sine * b_im;
                n1_re = sine * a_re + cosine * b_re;
                n1_im = sine * a_im + cosine * b_im;
                break;
            }
            case 11U: { // Rz
                const double half = theta * 0.5;
                const double cosine = cos(half);
                const double sine = sin(half);
                n0_re = a_re * cosine + a_im * sine;
                n0_im = a_im * cosine - a_re * sine;
                n1_re = b_re * cosine - b_im * sine;
                n1_im = b_im * cosine + b_re * sine;
                break;
            }
            default:
                return;
        }

        state[2 * basis] = n0_re;
        state[2 * basis + 1] = n0_im;
        state[2 * other] = n1_re;
        state[2 * other + 1] = n1_im;
    }
}
