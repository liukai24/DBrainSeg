function varargout = kvlClear( varargin )
%
%

numberOfOutputs = 0;
if nargout > numberOfOutputs
  error( 'Too many outputs requested' )
end

output = cell( 1, numberOfOutputs );
[ output{:} ] = kvlGEMSMatlab( 'Clear', varargin{:} );

for i = 1 : nargout
  varargout{ i } = output{ i };
end
