`timescale 1ns/1ps

module tb_CNN;
    localparam int CPB       = 27;
    localparam int N_VEC     = 20;
    localparam int PIX_COUNT = 384;
    localparam string HEX_DIR = "rtl/CNN/hex";

    logic clk = 0;
    logic uart_rx = 1;
    logic uart_tx;
    logic [5:0] led;

    // 27 MHz clock (~37.037 ns period)
    always #18.518 clk = ~clk;

    CNN dut (
        .clk     (clk),
        .uart_rx (uart_rx),
        .uart_tx (uart_tx),
        .led     (led)
    );

    logic [7:0] pixels_mem   [0 : N_VEC*PIX_COUNT - 1];
    logic [7:0] popcount_mem [0 : N_VEC*36 - 1];
    logic [7:0] pred_mem     [0 : N_VEC - 1];

    int pass_count = 0;
    int fail_count = 0;

    task automatic send_byte(input logic [7:0] b);
        uart_rx = 1'b0;
        repeat (CPB) @(posedge clk);
        for (int i = 0; i < 8; i++) begin
            uart_rx = b[i];
            repeat (CPB) @(posedge clk);
        end
        uart_rx = 1'b1;
        repeat (CPB) @(posedge clk);
    endtask

    task automatic recv_byte(output logic [7:0] b, output bit timed_out);
        int wait_cyc = 0;
        timed_out = 0;
        b = 8'h00;

        while (uart_tx === 1'b1) begin
            @(posedge clk);
            wait_cyc++;
            if (wait_cyc > 50000) begin
                timed_out = 1;
                return;
            end
        end

        repeat (CPB / 2) @(posedge clk);
        for (int i = 0; i < 8; i++) begin
            repeat (CPB) @(posedge clk);
            b[i] = uart_tx;
        end
        repeat (CPB) @(posedge clk);
    endtask

    task automatic run_frame(input int vec_idx, input bit packed_en, input string tag);
        logic [7:0] reply [0:47];
        bit timed_out;
        int base_px  = vec_idx * PIX_COUNT;
        int base_cnt = vec_idx * 36;
        logic [7:0] exp_cls, exp_best, exp_second, c;
        logic [31:0] t_compute, t_total;
        bit ok = 1;

        // Compute expected top-2 from golden popcounts (lowest index wins ties)
        exp_cls    = pred_mem[vec_idx];
        exp_best   = 0;
        exp_second = 0;
        for (int k = 0; k < 36; k++) begin
            c = popcount_mem[base_cnt + k];
            if (c > exp_best) begin
                exp_second = exp_best;
                exp_best   = c;
            end else if (c > exp_second) begin
                exp_second = c;
            end
        end

        // Transmit frame
        if (packed_en) begin
            send_byte(8'hAB);
            for (int i = 0; i < 96; i++) begin
                logic [7:0] pbyte;
                pbyte = {
                    pixels_mem[base_px + i*4 + 3][7:6],
                    pixels_mem[base_px + i*4 + 2][7:6],
                    pixels_mem[base_px + i*4 + 1][7:6],
                    pixels_mem[base_px + i*4 + 0][7:6]
                };
                send_byte(pbyte);
            end
        end else begin
            send_byte(8'hAA);
            for (int i = 0; i < PIX_COUNT; i++) begin
                send_byte(pixels_mem[base_px + i]);
            end
        end

        // Receive 48-byte reply
        for (int i = 0; i < 48; i++) begin
            recv_byte(reply[i], timed_out);
            if (timed_out) begin
                $display("FAIL [%s] vec %0d: RX timeout at reply byte %0d", tag, vec_idx, i);
                fail_count++;
                return;
            end
        end

        t_compute = {reply[43], reply[42], reply[41], reply[40]};
        t_total   = {reply[47], reply[46], reply[45], reply[44]};

        if (reply[0] !== 8'h55) begin
            $display("FAIL [%s] vec %0d: bad header 0x%02h", tag, vec_idx, reply[0]);
            ok = 0;
        end
        if (reply[1] !== exp_cls) begin
            $display("FAIL [%s] vec %0d: cls got %0d exp %0d", tag, vec_idx, reply[1], exp_cls);
            ok = 0;
        end
        if (reply[2] !== exp_best || reply[3] !== exp_second) begin
            $display("FAIL [%s] vec %0d: top2 got (%0d,%0d) exp (%0d,%0d)",
                     tag, vec_idx, reply[2], reply[3], exp_best, exp_second);
            ok = 0;
        end
        for (int k = 0; k < 36; k++) begin
            if (reply[4 + k] !== popcount_mem[base_cnt + k]) begin
                $display("FAIL [%s] vec %0d: count[%0d] got %0d exp %0d",
                         tag, vec_idx, k, reply[4 + k], popcount_mem[base_cnt + k]);
                ok = 0;
            end
        end
        if (led !== ~exp_cls[5:0]) begin
            $display("FAIL [%s] vec %0d: led got %06b exp %06b", tag, vec_idx, led, ~exp_cls[5:0]);
            ok = 0;
        end

        if (ok) begin
            pass_count++;
            if (vec_idx == 0) begin
                $display("PASS [%s] vec 0: cls=%0d best=%0d second=%0d t_compute=%0d t_total=%0d",
                         tag, reply[1], reply[2], reply[3], t_compute, t_total);
            end
        end else begin
            fail_count++;
        end
    endtask

    initial begin
        $readmemh({HEX_DIR, "/pixels.hex"},   pixels_mem);
        $readmemh({HEX_DIR, "/popcount.hex"}, popcount_mem);
        $readmemh({HEX_DIR, "/pred.hex"},     pred_mem);

        // Wait for power-on reset (RST_COUNT = 1000)
        repeat (1100) @(posedge clk);

        // 1. Raw mode (0xAA) - all 20 golden vectors
        $display("--- Pass 1: Raw mode (0xAA, 384 bytes) ---");
        for (int v = 0; v < N_VEC; v++) begin
            run_frame(v, 1'b0, "RAW");
        end

        // 2. Packed mode (0xAB) - all 20 golden vectors
        $display("--- Pass 2: Packed 2-bit mode (0xAB, 96 bytes) ---");
        for (int v = 0; v < N_VEC; v++) begin
            run_frame(v, 1'b1, "PACKED");
        end

        // 3. Mode switch-back (0xAB -> 0xAA)
        $display("--- Pass 3: Switch back to Raw mode (0xAA) ---");
        run_frame(0, 1'b0, "RAW_SWITCHBACK");

        // 4. Timeout recovery in packed mode
        $display("--- Pass 4: Timeout recovery (packed -> valid packed) ---");
        send_byte(8'hAB);
        for (int i = 0; i < 10; i++) send_byte(8'hA5);
        repeat (3500) @(posedge clk);
        run_frame(1, 1'b1, "PACKED_AFTER_TIMEOUT");

        // 5. Timeout recovery in raw mode
        $display("--- Pass 5: Timeout recovery (raw -> valid raw) ---");
        send_byte(8'hAA);
        for (int i = 0; i < 10; i++) send_byte(8'h5A);
        repeat (3500) @(posedge clk);
        run_frame(2, 1'b0, "RAW_AFTER_TIMEOUT");

        $display("========================================");
        $display("TOTAL: %0d PASS, %0d FAIL", pass_count, fail_count);
        $display("========================================");
        if (fail_count != 0) $fatal(1, "tb_CNN FAILED");
        $finish;
    end
endmodule