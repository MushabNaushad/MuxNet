// tb_cnn.sv  -  full model check: frontend + backend vs golden hex files
// Pass 0 = continuous pixels, Pass 1 = random gaps between pixels
`timescale 1ns/1ps
/* verilator lint_off BLKSEQ */
/* verilator lint_off UNUSEDSIGNAL */
/* verilator lint_off DECLFILENAME */
module tb_cnn;

    // ---------------- settings ----------------
    localparam int    NV        = 20;                 // golden vectors
    localparam string HEX       = "rtl/CNN/hex/";     // path to hex files (relative to where the sim runs)
    localparam int    FRAME_GAP = 100;                // idle cycles between frames (> window flush)
    localparam int    MAX_PRINT = 5;                  // mismatches printed per stage

    // ---------------- DUT ----------------
    logic         clk = 0, rst = 1;
    logic [7:0]   pixel = '0;
    logic         in_valid = 0;
    logic [767:0] data_out;
    logic         out_valid;

    frontend dut (
        .clk(clk), .rst(rst),
        .pixel(pixel), .in_valid(in_valid),
        .data_out(data_out), .out_valid(out_valid)
    );

    logic [5:0] cls, best, second;
    logic [5:0] counts [36];
    logic       b_valid;

    backend dut_b (
        .clk(clk), .rst(rst),
        .in_valid(out_valid), .data_in(data_out),
        .cls(cls), .best(best), .second(second),
        .counts(counts), .out_valid(b_valid)
    );

    always #5 clk = ~clk;

    // ---------------- golden memories ----------------
    logic [7:0]   pix_mem  [NV*384];
    logic [2:0]   th_mem   [NV*384];
    logic [15:0]  c1_mem   [NV*384];
    logic [15:0]  p1_mem   [NV*96];
    logic [31:0]  c2_mem   [NV*96];
    logic [31:0]  p2_mem   [NV*24];
    logic [767:0] flat_mem [NV];
    logic [7:0]   pop_mem  [NV*36];
    logic [7:0]   pred_mem [NV];
    logic [7:0]   lab_mem  [NV];
    int           correct = 0;

    // ---------------- per-stage bookkeeping ----------------
    // 0 therm, 1 conv1, 2 pool1, 3 conv2, 4 pool2, 5 flat, 6 win1 (c1_in), 7 win2 (c2_in),
    // 8 counts (36 popcounts), 9 pred (class), 10 top2 ({best, second})
    localparam int NS = 11;
    string names [NS] = '{"therm", "conv1", "pool1", "conv2", "pool2", "flat", "win1", "win2",
                          "counts", "pred", "top2"};
    int    per   [NS] = '{384, 384, 96, 96, 24, 1, 384, 96, 36, 1, 1};   // words per vector
    int    wid   [NS] = '{16, 16, 8, 8, 4, 1, 16, 8, 36, 1, 1};          // map width (for y/x print)
    int    cnt   [NS] = '{default: 0};
    int    errs  [NS] = '{default: 0};

    // expected conv input window: x[c*9 + ky*3 + kx] = map[c][y+ky-1][x+kx-1], 0 outside
    function automatic logic [143:0] win_exp(input int s, input int i);
        int v, p, y, x, yy, xx, W, H, C, base;
        logic [143:0] r;
        logic [31:0]  word;
        r = '0;
        if (s == 6) begin W = 16; H = 24; C = 3;  end
        else        begin W = 8;  H = 12; C = 16; end
        v = i / (W*H);  p = i % (W*H);  y = p / W;  x = p % W;  base = v * W * H;
        for (int ky = 0; ky < 3; ky++)
            for (int kx = 0; kx < 3; kx++) begin
                yy = y + ky - 1;  xx = x + kx - 1;
                if (yy >= 0 && yy < H && xx >= 0 && xx < W) begin
                    word = (s == 6) ? 32'(th_mem[base + yy*W + xx]) : 32'(p1_mem[base + yy*W + xx]);
                    for (int c = 0; c < C; c++) r[c*9 + ky*3 + kx] = word[c];
                end
            end
        return r;
    endfunction

    // expected {best, second} from the golden popcounts of vector v
    function automatic logic [11:0] top2_exp(input int v);
        int b, s2, c;
        b = 0;  s2 = 0;
        for (int k = 0; k < 36; k++) begin
            c = int'(pop_mem[v*36 + k]);
            if (c > b) begin s2 = b; b = c; end
            else if (c > s2) s2 = c;
        end
        return {6'(b), 6'(s2)};
    endfunction

    function automatic logic [767:0] expected(input int s, input int i);
        case (s)
            0:       return 768'(th_mem[i]);
            1:       return 768'(c1_mem[i]);
            2:       return 768'(p1_mem[i]);
            3:       return 768'(c2_mem[i]);
            4:       return 768'(p2_mem[i]);
            5:       return flat_mem[i];
            8:       return 768'(pop_mem[i]);
            9:       return 768'(pred_mem[i]);
            10:      return 768'(top2_exp(i));
            default: return 768'(win_exp(s, i));
        endcase
    endfunction

    task automatic check(input int s, input logic [767:0] got);
        int i, v, p;
        logic [767:0] exp;
        i   = cnt[s] % (NV * per[s]);                 // wraps for pass 1
        v   = i / per[s];
        p   = i % per[s];
        exp = expected(s, i);
        if (got !== exp) begin
            if (errs[s] < MAX_PRINT) begin
                $display("%s MISMATCH vec %0d pos %0d (y=%0d x=%0d): got %0h exp %0h diff %0h",
                         names[s], v, p, p / wid[s], p % wid[s], got, exp, got ^ exp);
                if (s == 6 || s == 7)                          // name the wrong taps
                    for (int k = 0; k < 144; k++)
                        if (got[k] !== exp[k])
                            $display("      bit %0d = c%0d w%0d%0d  got %0b exp %0b",
                                     k, k / 9, (k % 9) / 3, k % 3, got[k], exp[k]);
            end
            errs[s]++;
        end
        cnt[s]++;
    endtask

    // ---------------- monitors (sample on posedge, driver uses negedge) ----------------
    always @(posedge clk) begin
        if (!rst) begin
            if (in_valid)           check(0, 768'(dut.t));
            if (dut.out_valid_win1) check(1, 768'(dut.c1_out));
            if (dut.out_valid_p1)   check(2, 768'(dut.p1_out));
            if (dut.out_valid_win2) check(3, 768'(dut.c2_out));
            if (dut.out_valid_p2)   check(4, 768'(dut.p2_out));
            if (out_valid)          check(5, data_out);
            if (dut.out_valid_win1) check(6, 768'(dut.c1_in));
            if (dut.out_valid_win2) check(7, 768'(dut.c2_in));
            if (b_valid) begin
                if (cls == 6'(lab_mem[cnt[9] % NV])) correct++;
                $display("  vec %0d: pred %0d  true %0d  best %0d  second %0d",
                         cnt[9] % NV, cls, lab_mem[cnt[9] % NV], best, second);
                for (int k = 0; k < 36; k++) check(8, 768'(counts[k]));
                check(9,  768'(cls));
                check(10, 768'({best, second}));
            end
        end
    end

    // ---------------- driver ----------------
    task automatic send_frame(input int v, input bit gaps);
        int g;
        for (int p = 0; p < 384; p++) begin
            @(negedge clk);
            pixel    = pix_mem[v*384 + p];
            in_valid = 1;
            if (gaps) begin
                g = $urandom_range(0, 5);
                repeat (g) begin
                    @(negedge clk);
                    in_valid = 0;
                end
            end
        end
        @(negedge clk);
        in_valid = 0;
        repeat (FRAME_GAP) @(negedge clk);
    endtask

    // ---------------- main ----------------
    initial begin
        $readmemh({HEX, "pixels.hex"}, pix_mem);
        $readmemh({HEX, "therm.hex"},  th_mem);
        $readmemh({HEX, "conv1.hex"},  c1_mem);
        $readmemh({HEX, "pool1.hex"},  p1_mem);
        $readmemh({HEX, "conv2.hex"},  c2_mem);
        $readmemh({HEX, "pool2.hex"},  p2_mem);
        $readmemh({HEX, "flat.hex"},   flat_mem);
        $readmemh({HEX, "popcount.hex"}, pop_mem);
        $readmemh({HEX, "pred.hex"},   pred_mem);
        $readmemh({HEX, "labels.hex"}, lab_mem);

        repeat (5) @(negedge clk);
        rst = 0;
        repeat (5) @(negedge clk);

        for (int pass = 0; pass < 2; pass++) begin
            $display("---- pass %0d: %s ----", pass, pass == 0 ? "continuous" : "random gaps");
            for (int v = 0; v < NV; v++) send_frame(v, pass == 1);
        end
        repeat (200) @(negedge clk);

        // ---------------- summary ----------------
        begin
            static int total_err = 0;
            $display("\n stage\twords got / expected\terrors");
            for (int s = 0; s < NS; s++) begin
                $display(" %s\t%0d / %0d\t\t%0d", names[s], cnt[s], 2 * NV * per[s], errs[s]);
                total_err += errs[s];
                if (cnt[s] != 2 * NV * per[s]) total_err++;
            end
            $display("\n accuracy vs true labels: %0d / %0d (same as Python if pred passes)", correct, 2 * NV);
            if (total_err == 0) $display("\nPASS: full model is bit-exact with golden vectors");
            else                $display("\nFAIL: see mismatches / missing words above");
        end
        $finish;
    end

    // ---------------- watchdog ----------------
    initial begin
        #10_000_000;
        $display("TIMEOUT");
        $finish;
    end

endmodule
