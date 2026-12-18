module CNN #(
) (
    input logic clk,
    input logic uart_rx,
    output logic uart_tx,
    output logic [5:0] led
);
    logic rst = 1;
    logic rx_valid, tx_busy;
    logic tx_start = 0;
    logic [7:0] data_out_uart;
    logic [7:0] data_in_uart = '0;
    localparam int CPB       = 27;
    localparam int RST_COUNT = 1000;
    logic [9:0] rst_counter = '0;

    uart #(.CLOCKS_PER_BIT(CPB)) dut (
        .rx_in(uart_rx), .clk(clk), .rst(rst),
        .data_in(data_in_uart), .tx_start(tx_start),
        .tx_out(uart_tx), .data_out(data_out_uart),
        .rx_valid(rx_valid), .tx_busy(tx_busy)
    );

    logic [7:0] data_front;
    logic front_valid = 0;
    logic back_valid, out_ready;
    logic [767:0] data_back;
    logic soft_rst = 0;

    frontend frnt (
        .clk(clk), .rst(rst | soft_rst), .pixel(data_front),
        .in_valid(front_valid), .data_out(data_back),
        .out_valid(back_valid)
    );

    logic [5:0]   cls;
    logic [5:0]   best;
    logic [5:0]   second;
    logic [5:0]   counts [36];

    backend bck(
        .clk(clk), .rst(rst), .in_valid(back_valid),
        .data_in(data_back), .cls(cls), .best(best),
        .second(second), .counts(counts),
        .out_valid(out_ready)
    );

    typedef enum logic [1:0] {
        IDLE = 2'b00,
        START    = 2'b01,
        PROCESS   = 2'b10,
        STOP  = 2'b11
    } state_t;

    state_t current_state, next_state;
    initial led = 6'b111111;

    localparam int TIMEOUT = 2700;
    localparam int DATASIZE = 384;
    logic [$clog2(TIMEOUT)-1:0] timer;
    logic [$clog2(DATASIZE)-1:0] data_count;

    logic [7:0] tx_class, tx_best, tx_second;
    logic [(36*8)-1:0] tx_counts;
    logic [31:0] t_compute, t_total;
    logic [31:0] tx_t_compute, tx_t_total;
    logic data_ready = 0;

    logic packed_mode = 0;
    logic [7:0] buffer;
    logic [1:0] buffer_available;

    // FSM
    always_ff @(posedge clk or posedge rst) begin
        if (rst) begin
            current_state <= IDLE;
        end else begin
            current_state <= next_state;
        end
    end

    // Logic
    always_ff @(posedge clk) begin
        if(rst_counter >= RST_COUNT) begin
            rst <= 0;
            front_valid <= 0;
            soft_rst <= 0;
            data_ready <= 0;
            unique case(current_state)
                IDLE: begin
                    if(rx_valid && data_out_uart == 8'hAB) begin
                        packed_mode <= 1;
                    end else if(rx_valid && data_out_uart == 8'hAA) begin
                        packed_mode <= 0;
                    end
                end

                START: begin
                    timer <= 0;
                    data_count <= 0;
                    t_total <= 0;
                    t_compute <= 0;
                    buffer_available <= 0;
                end

                PROCESS: begin
                    t_total <= t_total + 1;
                    if(packed_mode) begin
                        if(rx_valid) begin
                            timer <= 0;
                            data_count <= data_count + 1;
                            data_front <= {data_out_uart[1:0], 6'b0};
                            buffer <= data_out_uart >> 2;
                            front_valid <= 1;
                            buffer_available <= 2'd3;
                        end else begin
                            if(buffer_available > 0) begin
                                data_front <= {buffer[1:0], 6'b0};
                                buffer <= {2'b00, buffer[7:2]};
                                front_valid <= 1;
                                buffer_available <= buffer_available - 1;
                                data_count <= data_count + 1;
                            end else if (timer == TIMEOUT) begin
                                timer <= 0;
                                soft_rst <= 1;
                            end else begin
                                timer <= timer + 1;
                            end
                        end
                    end else begin
                        if(rx_valid) begin
                            timer <= 0;
                            data_count <= data_count + 1;
                            data_front <= data_out_uart;
                            front_valid <= 1;
                        end else begin
                            if (timer == TIMEOUT) begin
                                timer <= 0;
                                soft_rst <= 1;
                            end else begin
                                timer <= timer + 1;
                            end
                        end
                    end
                end

                STOP: begin
                    if(out_ready) begin
                        data_ready <= 1;
                    end else begin
                        t_compute <= t_compute + 1;
                        t_total <= t_total + 1;
                    end
                end
            endcase

        end else begin
            rst <= 1;
            rst_counter <= rst_counter + 1;
            packed_mode <= 0;
            buffer_available <= 0;
        end
    end

    always_comb begin
        next_state = current_state;
        unique case(current_state)
            IDLE: begin
                if(rx_valid && data_out_uart == 8'hAA || rx_valid && data_out_uart == 8'hAB) begin
                    next_state = START;
                end
            end

            START: begin
                next_state = PROCESS;
            end

            PROCESS: begin
                if(rx_valid) begin
                    if(data_count == DATASIZE - 1) begin
                        next_state = STOP;
                    end
                end else if (buffer_available >0 ) begin
                    if(data_count == DATASIZE - 1) begin
                        next_state = STOP;
                    end
                end else begin
                    if (timer == TIMEOUT) begin
                        next_state = IDLE;
                    end
                end
            end

            STOP: begin
                if(out_ready) begin
                    next_state = IDLE;
                end
            end

        endcase
    end

    typedef enum logic {
        TX_IDLE  = 1'b0,
        TRANSMIT = 1'b1
    } state_p;

    state_p tx_current_state, tx_next_state;
    logic [5:0] tx_counter;

    // FSM
    always_ff @(posedge clk or posedge rst) begin
        if (rst) begin
            tx_current_state <= TX_IDLE;
        end else begin
            tx_current_state <= tx_next_state;
        end
    end

    // Logic TX
    always_ff @(posedge clk) begin
        if (rst) begin
            tx_t_compute <= 0;
            tx_t_total <= 0;
            tx_counter <= 0;
            tx_start <= 0;
        end else begin
            tx_start <= 0;
            unique case (tx_current_state)
                TX_IDLE: begin
                    if(data_ready) begin
                        tx_t_compute <= t_compute;
                        tx_t_total <= t_total;
                        tx_best <= best;
                        tx_second <= second;
                        for (int k = 0; k < 36; k++) begin
                            tx_counts[k*8 +: 8] <= counts[k];
                        end
                        tx_class <= cls;
                        tx_counter <= 0;
                        led <= ~cls;
                    end
                end

                TRANSMIT: begin
                    if(!tx_busy && !tx_start && tx_counter < 6'd48) begin
                        tx_start <= 1;
                        tx_counter <= tx_counter + 1;
                        unique case(tx_counter) inside
                            6'd00: begin
                                data_in_uart <= 8'h55;
                            end
                            6'd01:begin
                                data_in_uart <= tx_class;
                            end
                            6'd02:begin
                                data_in_uart <= tx_best;
                            end
                            6'd03:begin
                                data_in_uart <= tx_second;
                            end
                            [6'd04 : 6'd39]:begin
                                data_in_uart <= tx_counts[(tx_counter-4)*8 +: 8];
                            end
                            [6'd40 : 6'd43]:begin
                                data_in_uart <= tx_t_compute[(tx_counter-40)*8 +: 8];
                            end
                            [6'd44 : 6'd47]:begin
                                data_in_uart <= tx_t_total[(tx_counter-44)*8 +: 8];
                            end
                            default: begin
                                data_in_uart <= 8'h00;
                            end
                        endcase
                    end
                end

            endcase
        end
    end

    always_comb begin
        tx_next_state = tx_current_state;
        unique case (tx_current_state)
            TX_IDLE: begin
                if(data_ready) begin
                    tx_next_state = TRANSMIT;
                end
            end

            TRANSMIT: begin
                if(tx_counter == 6'd48) begin
                    tx_next_state = TX_IDLE;
                end
            end
        endcase
    end


endmodule
