/* ttn_check <in.ttir> <out.ptx> <capability> <ptx_version> <num_warps> <run_ttir_passes> [libdevice]
 * Verification helper only; not part of the shipped library. */
#include <stdio.h>
#include <stdlib.h>

#include "ttn.h"

int main(int argc, char **argv) {
  if (argc < 7) {
    fprintf(stderr, "usage: %s in.ttir out.ptx capability ptx_version num_warps run_ttir_passes [libdevice]\n", argv[0]);
    return 2;
  }
  FILE *f = fopen(argv[1], "rb");
  if (!f) return perror(argv[1]), 2;
  fseek(f, 0, SEEK_END);
  long size = ftell(f);
  fseek(f, 0, SEEK_SET);
  char *text = malloc((size_t)size);
  if (fread(text, 1, (size_t)size, f) != (size_t)size) return fclose(f), 2;
  fclose(f);

  ttn_options o;
  ttn_default_options(&o);
  o.capability = atoi(argv[3]);
  o.ptx_version = atoi(argv[4]);
  o.num_warps = atoi(argv[5]);
  o.run_ttir_passes = atoi(argv[6]);
  o.libdevice_path = argc > 7 ? argv[7] : NULL;
  o.source_name = argv[1]; /* match triton.compile(path) debug info */

  ttn_result r;
  int rc = ttn_compile(text, (size_t)size, &o, &r);
  free(text);
  if (rc) {
    fprintf(stderr, "error: %s\n", r.error);
    ttn_result_free(&r);
    return 1;
  }
  FILE *out = fopen(argv[2], "wb");
  fwrite(r.ptx, 1, r.ptx_size, out);
  fclose(out);
  printf("{\"name\": \"%s\", \"num_warps\": %d, \"shared\": %d, \"global_scratch_size\": %d, \"profile_scratch_size\": %d}\n",
         r.kernel_name, r.num_warps, r.shared, r.global_scratch_size, r.profile_scratch_size);
  ttn_result_free(&r);
  return 0;
}
